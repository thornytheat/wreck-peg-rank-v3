"""End-to-end orchestration pipeline for shipwreck timber PEG consolidation ranking."""

from __future__ import annotations

import gc
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from wreck_peg_rank.bath_combiner import (
    ShardReduction,
    empty_reduction,
    merge_shard_reductions,
    reduction_from_json,
    reduction_to_json,
)
from wreck_peg_rank.conserve_audit.service import compare_rankings, verify_five_state_equivalence
from wreck_peg_rank.decay_gate.contracts import DecayGatePolicy
from wreck_peg_rank.decay_gate.service import apply_decay_gate, default_decay_gate_policy
from wreck_peg_rank.hull_archive.contracts import (
    ArchiveSnapshot,
    BatchConflictError,
    BoardValidityVerdict,
    RuleEpochRecord,
    WeightCheckpoint,
)
from wreck_peg_rank.hull_archive.service import HullArchiveStore, compute_payload_digest
from wreck_peg_rank.polymer_norm.service import build_epoch_norm_profile, normalize_batch
from wreck_peg_rank.soak_ranker.contracts import RankerConfig
from wreck_peg_rank.soak_ranker.service import (
    SoakRankerAccumulator,
    build_plan_contributions,
    load_ranker_config,
    rank_gated_vectors,
)
from wreck_peg_rank.bath_combiner.service import reduce_contributions
from wreck_peg_rank.timber_intake.contracts import DesaltWindow, TimberPlanRecord
from wreck_peg_rank.timber_intake.service import (
    clip_and_mask_batch,
    default_desalt_window,
    parse_timber_records,
    slice_micro_batches,
)

_HARD_GATE_REASONS = (
    "bath_liquor_frozen", "peg_molecular_weight_violation", "zero_or_negative_soak_duration",
)


class WreckPegPipeline:
    """Coordinates intake, normalization, decay gating, micro-batch ranking, and WAL archive."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        window: DesaltWindow | None = None,
        gate_policy: DecayGatePolicy | None = None,
    ) -> None:
        self.store = HullArchiveStore(db_path=db_path)
        self.window = window or default_desalt_window()
        self.gate_policy = gate_policy or default_decay_gate_policy()
        # In-process cache holding only the *merged* epoch reduction (O(feature_dim), independent
        # of shard count). Per-shard reductions are persisted to SQLite as JSON and re-read only
        # when a shard is replaced (retry) or retracted, keeping steady-state Python memory O(1).
        self._epoch_reduction_cache: dict[str, ShardReduction] = {}
        # A full collection is only triggered once the process has accumulated this many shard
        # commits, so small/benchmark workloads pay no GC cost while long ingest runs reclaim the
        # pymalloc arena high-water mark left by per-batch screening vectors.
        self._commits_since_gc = 0
        self._gc_period = 16
        for epoch in ("peg-v2.1", "peg-v2.2"):
            try:
                self.store.register_rule_epoch(load_ranker_config(epoch))
            except KeyError:
                continue

    def close(self) -> None:
        self.store.close()

    def register_rule_epoch(
        self, rule_epoch: str, initial_weights: Sequence[float],
        learning_rate: float = 0.08, l2_penalty: float = 0.015, max_grad_norm: float = 1.5,
    ) -> RuleEpochRecord:
        cfg = RankerConfig(rule_epoch, tuple(float(w) for w in initial_weights), float(learning_rate), float(l2_penalty), float(max_grad_norm))
        return self.store.register_rule_epoch(cfg)

    def _resolve_epoch_config(self, rule_epoch: str) -> RankerConfig:
        stored = self.store.get_rule_epoch(rule_epoch)
        if stored is not None:
            return RankerConfig(stored.rule_epoch, stored.initial_weights, stored.learning_rate, stored.l2_penalty, stored.max_grad_norm)
        cfg = load_ranker_config(rule_epoch)
        self.store.register_rule_epoch(cfg)
        return cfg

    def _resolve_norm_profile(self, rule_epoch: str):
        try:
            return build_epoch_norm_profile(rule_epoch)
        except KeyError:
            return build_epoch_norm_profile("peg-v2.1")

    def _screen_batch(self, records, rule_epoch: str, norm_profile):
        """Run intake -> normalization -> decay gate for one batch, returning gated vectors and stats."""
        masked, _ = clip_and_mask_batch(records, window=self.window, keep_masked=True)
        all_gated = []
        norm_stats = {"sentinel_replacements": 0, "extreme_compressions": 0, "zero_variance_guarded": 0}
        gate_stats = {
            "passed_count": 0, "damped_outlier_count": 0, "quarantined_count": 0,
            "keel_protected_count": 0, "hard_gate_rejected_count": 0,
        }
        for part in slice_micro_batches(masked, batch_size=8, active_only=True):
            vecs, norm_rep = normalize_batch(part.records, norm_profile)
            gated, gate_rep = apply_decay_gate(vecs, self.gate_policy)
            all_gated.extend(gated)
            norm_stats["sentinel_replacements"] += norm_rep.sentinel_replacements
            norm_stats["extreme_compressions"] += norm_rep.extreme_compressions
            norm_stats["zero_variance_guarded"] += norm_rep.zero_variance_guarded
            gate_stats["passed_count"] += gate_rep.passed_count
            gate_stats["damped_outlier_count"] += gate_rep.damped_outlier_count
            gate_stats["quarantined_count"] += gate_rep.quarantined_count
            gate_stats["keel_protected_count"] += gate_rep.keel_protected_count
            gate_stats["hard_gate_rejected_count"] += sum(
                1 for item in gated
                if item.gate_status == "quarantined" and item.reason in _HARD_GATE_REASONS
            )
        return all_gated, norm_stats, gate_stats

    def _shard_reduction(self, gated_vectors, cfg: RankerConfig, rule_epoch: str) -> ShardReduction:
        """Reduce one shard's gated vectors into an order-invariant fixed-point ShardReduction."""
        contributions = build_plan_contributions(gated_vectors, cfg.initial_weights, rule_epoch)
        return reduce_contributions(contributions, rule_epoch, len(cfg.initial_weights))

    def _load_epoch_reduction(self, rule_epoch: str, feature_dim: int) -> ShardReduction:
        """Return the merged epoch reduction, rebuilding it from SQLite shard reductions on demand."""
        cached = self._epoch_reduction_cache.get(rule_epoch)
        if cached is not None:
            return cached
        merged = empty_reduction(rule_epoch, feature_dim)
        for entry in self.store.list_active_shard_entries(rule_epoch):
            if not entry.reduction_json:
                continue
            merged = merge_shard_reductions([merged, reduction_from_json(entry.reduction_json)])
        self._epoch_reduction_cache[rule_epoch] = merged
        return merged

    def _fold_shard_reduction(self, rule_epoch: str, shard_id: str, shard_reduction: ShardReduction) -> ShardReduction:
        """Associatively fold one shard reduction into the cached merged epoch reduction."""
        existing_shard = self.store.get_shard_reduction_json(rule_epoch, shard_id)
        if existing_shard is not None:
            # Replacing an existing shard (retry). The durable row still holds the OLD reduction
            # until the commit lands, so rebuild from every *other* active shard and fold the new
            # reduction on top exactly once — never re-read the shard being replaced.
            others = empty_reduction(rule_epoch, shard_reduction.feature_dim)
            for entry in self.store.list_active_shard_entries(rule_epoch):
                if entry.shard_id == shard_id or not entry.reduction_json:
                    continue
                others = merge_shard_reductions([others, reduction_from_json(entry.reduction_json)])
            merged = merge_shard_reductions([others, shard_reduction])
        else:
            current = self._epoch_reduction_cache.get(rule_epoch)
            if current is None:
                current = empty_reduction(rule_epoch, shard_reduction.feature_dim)
            merged = merge_shard_reductions([current, shard_reduction])
        self._epoch_reduction_cache[rule_epoch] = merged
        return merged

    def _rebuild_epoch_reduction(self, rule_epoch: str, feature_dim: int) -> ShardReduction:
        """Force a cache rebuild from durable shard reductions (used after retraction)."""
        self._epoch_reduction_cache.pop(rule_epoch, None)
        return self._load_epoch_reduction(rule_epoch, feature_dim)

    def _step_from_reduction(
        self, cfg: RankerConfig, reduction: ShardReduction,
    ):
        """Apply one L2/clipped gradient step to an already-merged epoch reduction."""
        accumulator = SoakRankerAccumulator(cfg, initial_weights=cfg.initial_weights, strict_epoch_lock=True)
        accumulator.absorb_shard_reduction(reduction)
        return accumulator, accumulator.finalize_step()

    def process_batch(
        self, batch_id: str, raw_records: Sequence[TimberPlanRecord | dict[str, Any]],
        rule_epoch: str = "peg-v2.1", shard_id: str | None = None,
        batch_size: int = 8, verify_equivalence: bool = False, allow_retry: bool = False,
    ) -> dict[str, Any]:
        """Screen one batch, fold its shard reduction into the epoch, and persist atomically."""
        if not batch_id or not batch_id.strip():
            raise ValueError("batch_id must be non-empty")
        resolved_shard = shard_id or f"shard-{batch_id}"
        records = parse_timber_records(raw_records, default_rule_epoch=rule_epoch, default_shard_id=resolved_shard)
        serialized = [rec.to_dict() for rec in records]
        digest = compute_payload_digest({"rule_epoch": rule_epoch, "shard_id": resolved_shard, "records": serialized})

        receipt_row = self.store.get_batch_receipt_row(batch_id)
        if receipt_row is not None and receipt_row["payload_digest"] == digest:
            payload = dict(json.loads(receipt_row["response_json"]), replayed=True)
            payload.setdefault("retry", {"is_retry": False, "retry_count": 0})
            return payload
        if receipt_row is not None and not allow_retry:
            # A reordered/distinct-payload retransmission is rejected by default; callers must
            # explicitly claim their single out-of-order retry via allow_retry=True.
            raise BatchConflictError(
                f"Batch {batch_id} retransmitted with a different payload sequence; "
                "set allow_retry=True to consume the single allowed retry"
            )
        if receipt_row is not None:
            retry_entry = self.store.admit_retry(batch_id, digest)
            is_retry = True
        else:
            prior_retry = self.store.get_retry_entry(batch_id)
            is_retry = prior_retry is not None
            retry_entry = self.store.admit_retry(batch_id, digest)

        cfg = self._resolve_epoch_config(rule_epoch)
        ckpt = self.store.get_checkpoint(rule_epoch)
        assert ckpt is not None
        fence_before = self.store.get_epoch_fence(rule_epoch)
        assert fence_before is not None
        norm_profile = self._resolve_norm_profile(rule_epoch)

        _, intake_summary = clip_and_mask_batch(records, window=self.window, keep_masked=True)

        # Compute this shard's own reduction once (O(this batch)) and fold it into the cached epoch
        # reduction with associative integer math (O(feature_dim)). The cache backup lets us roll
        # back in-memory state if the atomic checkpoint commit fails its optimistic-lock check.
        gated, norm_stats, gate_stats = self._screen_batch(records, rule_epoch, norm_profile)
        shard_reduction = self._shard_reduction(gated, cfg, rule_epoch)
        shard_reduction_json = reduction_to_json(shard_reduction)

        cached_epoch_before = self._epoch_reduction_cache.get(rule_epoch)
        epoch_reduction = self._fold_shard_reduction(rule_epoch, resolved_shard, shard_reduction)
        try:
            _, canonical_step = self._step_from_reduction(cfg, epoch_reduction)
            post_ranked = rank_gated_vectors(gated, canonical_step.updated_weights, rule_epoch)
            pre_ranked = rank_gated_vectors(gated, cfg.initial_weights, rule_epoch)
            consistency = compare_rankings(pre_ranked, post_ranked).to_dict()
            del pre_ranked

            response: dict[str, Any] = {
                "batch_id": batch_id, "shard_id": resolved_shard, "rule_epoch": rule_epoch, "replayed": False,
                "retry": {"is_retry": is_retry, "retry_count": retry_entry.retry_count},
                "board_fence_revision": fence_before.fence_revision,
                "intake": asdict(intake_summary), "normalization": norm_stats, "decay_gate": gate_stats,
                "step": {
                    "active_count": canonical_step.active_count,
                    "total_weight": round(canonical_step.total_weight, 8),
                    "mean_loss": round(canonical_step.mean_loss, 12),
                    "raw_grad_norm": round(canonical_step.raw_grad_norm, 12),
                    "clipped_grad_norm": round(canonical_step.clipped_grad_norm, 12),
                    "was_clipped": canonical_step.was_clipped,
                    "reduction_digest": canonical_step.reduction_digest,
                    "score_mean": round(canonical_step.score_mean, 12),
                    "score_variance": round(canonical_step.score_variance, 12),
                },
                "weights": [round(w, 12) for w in canonical_step.updated_weights],
                "consistency": consistency,
                "ranked_plans": [item.to_dict() for item in post_ranked],
            }
            if verify_equivalence:
                response["five_state_audit"] = verify_five_state_equivalence(
                    records, rule_epoch, max(1, batch_size)
                ).to_dict()

            new_ckpt, receipt = self.store.commit_batch_transaction(
                batch_id, digest, rule_epoch, resolved_shard, ckpt.revision, ckpt.weights,
                canonical_step.updated_weights,
                1 if canonical_step.active_count > 0 else 0,
                canonical_step.reduction_digest, serialized, response,
                reduction_json=shard_reduction_json,
            )
        except Exception:
            # Commit never landed: restore the merged reduction cache to its pre-fold state.
            if cached_epoch_before is None:
                self._epoch_reduction_cache.pop(rule_epoch, None)
            else:
                self._epoch_reduction_cache[rule_epoch] = cached_epoch_before
            raise

        # Commit landed: the folded shard reduction is now the authoritative cached epoch state.
        self.store.sync_epoch_fence_checkpoint(rule_epoch, new_ckpt.revision)
        self._commits_since_gc += 1
        if self._commits_since_gc >= self._gc_period:
            # Reclaim the screening-vector arena on long ingest runs; skipped on small workloads.
            gc.collect()
            self._commits_since_gc = 0
        return dict(receipt.response_payload, checkpoint_revision=new_ckpt.revision)

    def supersede_epoch_fence(self, rule_epoch: str) -> dict[str, Any]:
        """Mark all leaderboards of this rule epoch superseded after a conflicting concurrent revision."""
        if self.store.get_rule_epoch(rule_epoch) is None:
            raise KeyError(f"Unknown rule epoch: {rule_epoch}")
        ckpt = self.store.get_checkpoint(rule_epoch)
        assert ckpt is not None
        fence = self.store.bump_epoch_fence(rule_epoch, ckpt.revision)
        return fence.to_dict()

    def adjudicate_board(self, rule_epoch: str, board_fence_revision: int) -> dict[str, Any]:
        """Adjudicate whether a previously published leaderboard is still usable under the current fence."""
        verdict: BoardValidityVerdict = self.store.adjudicate_board(rule_epoch, int(board_fence_revision))
        return verdict.to_dict()

    def retract_shard(self, shard_id: str, reason: str = "contaminated_bath_retraction") -> dict[str, Any]:
        """Atomically retract a tank shard and merge the remaining persisted shard reductions."""
        rule_epoch, remaining = self.store.mark_shard_retracted(shard_id, reason=reason)
        cfg = self._resolve_epoch_config(rule_epoch)
        current_ckpt = self.store.get_checkpoint(rule_epoch)
        assert current_ckpt is not None

        # Drop the cached merged reduction and rebuild it from the surviving durable shard
        # reductions: identical to never ingesting the retracted shard.
        epoch_reduction = self._rebuild_epoch_reduction(rule_epoch, len(cfg.initial_weights))
        _, step_res = self._step_from_reduction(cfg, epoch_reduction)
        replayed_steps = 1 if step_res.active_count > 0 else 0

        rolled_ckpt: WeightCheckpoint = self.store.update_checkpoint_optimistic(
            rule_epoch, current_ckpt.revision, step_res.updated_weights, replayed_steps,
            step_res.reduction_digest,
        )
        self.store.sync_epoch_fence_checkpoint(rule_epoch, rolled_ckpt.revision)
        return {
            "retracted_shard_id": shard_id, "reason": reason, "rule_epoch": rule_epoch,
            "remaining_active_shards": [e.shard_id for e in remaining],
            "replayed_steps": replayed_steps, "checkpoint": rolled_ckpt.to_dict(),
        }

    def archive_summary(self) -> dict[str, Any]:
        snap: ArchiveSnapshot = self.store.snapshot()
        fences = []
        for rule in snap.rule_epochs:
            fence = self.store.get_epoch_fence(rule.rule_epoch)
            if fence is not None:
                fences.append(fence.to_dict())
        return {
            "journal_mode": snap.journal_mode, "batch_count": snap.batch_count,
            "active_shards": list(snap.active_shards), "retracted_shards": list(snap.retracted_shards),
            "rule_epochs": [r.to_dict() for r in snap.rule_epochs], "checkpoints": [c.to_dict() for c in snap.checkpoints],
            "epoch_fences": fences,
        }

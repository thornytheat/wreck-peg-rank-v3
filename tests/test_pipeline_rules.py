"""End-to-end pipeline tests for retry rejection, hard gates, split/full equivalence, fences."""

from __future__ import annotations

import unittest

from wreck_peg_rank.conserve_audit import generate_synthetic_specimens
from wreck_peg_rank.hull_archive import BatchConflictError, RetryExhaustedError
from wreck_peg_rank.pipeline import WreckPegPipeline
from wreck_peg_rank.timber_intake import TimberPlanRecord


def _valid_record(specimen_id: str, **overrides) -> TimberPlanRecord:
    fields = dict(
        specimen_id=specimen_id,
        plan_code="PEG-1500",
        tank_slot=f"TANK-01-{specimen_id}",
        desalt_hours=80.0,
        max_moisture_pct=280.0,
        basic_density_g_cm3=0.34,
        peg_molecular_weight=1500.0,
        bath_temp_c=42.0,
        bath_conc_pct=32.0,
        soak_duration_h=180.0,
        chloride_ppm=95.0,
        volume_dm3=14.0,
    )
    fields.update(overrides)
    return TimberPlanRecord(**fields)


class TestPipelineRetrySemantics(unittest.TestCase):
    def test_same_payload_replay_is_idempotent_and_does_not_consume_retry(self) -> None:
        pipe = WreckPegPipeline(":memory:")
        try:
            records = [_valid_record("S1"), _valid_record("S2")]
            first = pipe.process_batch("b-1", records, shard_id="tank-a")
            replay = pipe.process_batch("b-1", records, shard_id="tank-a")
            self.assertFalse(first["retry"]["is_retry"])
            self.assertTrue(replay["replayed"])
            entry = pipe.store.get_retry_entry("b-1")
            assert entry is not None
            self.assertEqual(entry.retry_count, 0)
        finally:
            pipe.close()

    def test_reordered_retransmission_rejected_by_default_then_single_retry_honored(self) -> None:
        pipe = WreckPegPipeline(":memory:")
        try:
            payload_v1 = [_valid_record("S1"), _valid_record("S2")]
            payload_v2 = [_valid_record("S2"), _valid_record("S1"), _valid_record("S3")]
            payload_v3 = [_valid_record("S4")]

            first = pipe.process_batch("b-9", payload_v1, shard_id="tank-a")
            self.assertEqual(first["retry"]["retry_count"], 0)

            # An implicit reordered retransmission is rejected as a batch conflict.
            with self.assertRaises(BatchConflictError):
                pipe.process_batch("b-9", payload_v2, shard_id="tank-a")

            # Claiming the explicit out-of-order retry is honored exactly once.
            retry = pipe.process_batch("b-9", payload_v2, shard_id="tank-a", allow_retry=True)
            self.assertTrue(retry["retry"]["is_retry"])
            self.assertEqual(retry["retry"]["retry_count"], 1)

            # Even an explicit second retry is rejected: the budget is permanently exhausted.
            with self.assertRaises(RetryExhaustedError):
                pipe.process_batch("b-9", payload_v3, shard_id="tank-a", allow_retry=True)
        finally:
            pipe.close()

    def test_retry_replacing_shard_matches_clean_ingestion_of_new_payload(self) -> None:
        records_v1 = [_valid_record("S1"), _valid_record("S2")]
        records_v2 = [_valid_record("S2"), _valid_record("S3"), _valid_record("S4")]

        live = WreckPegPipeline(":memory:")
        reference = WreckPegPipeline(":memory:")
        try:
            live.process_batch("b-r", records_v1, shard_id="tank-r")
            live.process_batch("b-r", records_v2, shard_id="tank-r", allow_retry=True)

            # A clean pipeline that only ever ingested the replacement payload must match.
            reference.process_batch("b-clean", records_v2, shard_id="tank-r")

            ck_live = live.store.get_checkpoint("peg-v2.1")
            ck_ref = reference.store.get_checkpoint("peg-v2.1")
            assert ck_live is not None and ck_ref is not None
            self.assertEqual(ck_live.weights, ck_ref.weights)
            # The replaced shard holds exactly the new payload, and no duplicate shard remains.
            entries = live.store.list_active_shard_entries("peg-v2.1")
            self.assertEqual([e.shard_id for e in entries], ["tank-r"])
            self.assertEqual(len(entries[0].records_payload), 3)
        finally:
            live.close()
            reference.close()

    def test_hard_gated_records_absent_from_leaderboard_and_weights(self) -> None:
        pipe = WreckPegPipeline(":memory:")
        try:
            records = [
                _valid_record("GOOD-1"),
                _valid_record("FROZEN-1", bath_temp_c=-8.0),
                _valid_record("MW-BAD", peg_molecular_weight=99999.0),
                _valid_record("DUR-ZERO", soak_duration_h=0.0),
                _valid_record("MISSING-OK", bath_temp_c=None, peg_molecular_weight=None),
            ]
            result = pipe.process_batch("b-gate", records, shard_id="tank-g")
            ranked_ids = {item["specimen_id"] for item in result["ranked_plans"]}
            self.assertEqual(ranked_ids, {"GOOD-1", "MISSING-OK"})
            self.assertEqual(result["decay_gate"]["hard_gate_rejected_count"], 3)
            self.assertEqual(result["step"]["active_count"], 2)
        finally:
            pipe.close()


class TestSplitVsFullEquivalence(unittest.TestCase):
    def test_split_revisions_match_single_full_batch_weights_and_ranking(self) -> None:
        specs = generate_synthetic_specimens(count=12, rule_epoch="peg-v2.1", seed=717)
        split_pipe = WreckPegPipeline(":memory:")
        full_pipe = WreckPegPipeline(":memory:")
        try:
            split_pipe.process_batch("p1", specs[:4], shard_id="tank-1", batch_size=2)
            split_pipe.process_batch("p2", specs[4:8], shard_id="tank-2", batch_size=2)
            split_pipe.process_batch("p3", specs[8:], shard_id="tank-3", batch_size=2)

            full_pipe.process_batch("full", specs, shard_id="tank-full", batch_size=8)

            ck_split = split_pipe.store.get_checkpoint("peg-v2.1")
            ck_full = full_pipe.store.get_checkpoint("peg-v2.1")
            assert ck_split is not None and ck_full is not None
            self.assertEqual(ck_split.weights, ck_full.weights)

            split_ranked = split_pipe.process_batch("view-split", specs, shard_id="tank-v1", batch_size=4)
            full_ranked = full_pipe.process_batch("view-full", specs, shard_id="tank-v2", batch_size=4)
            # Both pipelines carry identical weights, so leaderboards must match order-for-order.
            self.assertEqual(
                [(r["specimen_id"], r["plan_code"], r["tank_slot"]) for r in split_ranked["ranked_plans"]],
                [(r["specimen_id"], r["plan_code"], r["tank_slot"]) for r in full_ranked["ranked_plans"]],
            )
        finally:
            split_pipe.close()
            full_pipe.close()

    def test_retry_replacing_one_shard_among_many_matches_clean_three_shard_state(self) -> None:
        specs = generate_synthetic_specimens(count=12, rule_epoch="peg-v2.1", seed=818)
        a, b, replacement_c = specs[:4], specs[4:8], specs[8:]
        live = WreckPegPipeline(":memory:")
        reference = WreckPegPipeline(":memory:")
        try:
            live.process_batch("a", a, shard_id="tank-a", batch_size=2)
            live.process_batch("b", b, shard_id="tank-b", batch_size=2)
            live.process_batch("c-orig", specs[8:10], shard_id="tank-c", batch_size=2)
            # Replace the middle-late shard tank-c via the single allowed retry.
            live.process_batch("c-orig", replacement_c, shard_id="tank-c", batch_size=2, allow_retry=True)

            reference.process_batch("a", a, shard_id="tank-a", batch_size=2)
            reference.process_batch("b", b, shard_id="tank-b", batch_size=2)
            reference.process_batch("c-clean", replacement_c, shard_id="tank-c", batch_size=2)

            self.assertEqual(
                live.store.get_checkpoint("peg-v2.1").weights,
                reference.store.get_checkpoint("peg-v2.1").weights,
            )
            self.assertEqual(
                [e.shard_id for e in live.store.list_active_shard_entries("peg-v2.1")],
                ["tank-a", "tank-b", "tank-c"],
            )
        finally:
            live.close()
            reference.close()


class TestPipelineFenceAdjudication(unittest.TestCase):
    def test_supersede_invalidates_old_boards_but_keeps_archive_reconcilable(self) -> None:
        pipe = WreckPegPipeline(":memory:")
        try:
            records = [_valid_record("S1"), _valid_record("S2")]
            result = pipe.process_batch("b-fence", records, shard_id="tank-f")
            board_fence = result["board_fence_revision"]
            self.assertEqual(board_fence, 0)

            before = pipe.adjudicate_board("peg-v2.1", board_fence)
            self.assertTrue(before["usable"])

            fence = pipe.supersede_epoch_fence("peg-v2.1")
            self.assertEqual(fence["fence_revision"], 1)

            stale = pipe.adjudicate_board("peg-v2.1", board_fence)
            self.assertFalse(stale["usable"])
            fresh = pipe.adjudicate_board("peg-v2.1", fence["fence_revision"])
            self.assertTrue(fresh["usable"])

            # The fence history is durable in the archive and visible in the summary.
            summary = pipe.archive_summary()
            self.assertEqual(summary["epoch_fences"][0]["fence_revision"], 1)
            self.assertGreaterEqual(summary["batch_count"], 1)
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()

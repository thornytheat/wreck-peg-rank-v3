"""Contracts for SQLite WAL conservation archive persistence and concurrency errors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class BatchConflictError(RuntimeError):
    """Raised when a batch_id is replayed with a different payload digest."""


class RetryExhaustedError(RuntimeError):
    """Raised when a batch_id is retransmitted with a new payload more than once."""


class EpochFenceConflictError(RuntimeError):
    """Raised when a board revision is adjudicated against an already-superseded epoch fence."""


class OptimisticLockError(RuntimeError):
    """Raised when a checkpoint update supplies a stale revision number."""


@dataclass(frozen=True)
class RuleEpochRecord:
    """Persisted consolidation rule generation definition."""

    rule_epoch: str
    initial_weights: tuple[float, ...]
    learning_rate: float
    l2_penalty: float
    max_grad_norm: float
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_epoch": self.rule_epoch,
            "initial_weights": list(self.initial_weights),
            "learning_rate": self.learning_rate,
            "l2_penalty": self.l2_penalty,
            "max_grad_norm": self.max_grad_norm,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class WeightCheckpoint:
    """Optimistically versioned weight snapshot for one rule epoch."""

    rule_epoch: str
    revision: int
    step_index: int
    weights: tuple[float, ...]
    reduction_digest: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_epoch": self.rule_epoch,
            "revision": self.revision,
            "step_index": self.step_index,
            "weights": [round(w, 12) for w in self.weights],
            "reduction_digest": self.reduction_digest,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class BatchReceipt:
    """Idempotency receipt for an ingested consolidation batch."""

    batch_id: str
    payload_digest: str
    rule_epoch: str
    shard_id: str
    checkpoint_revision: int
    response_payload: dict[str, Any]
    replayed: bool
    created_at: str


@dataclass(frozen=True)
class ShardLedgerEntry:
    """One conservation tank shard entry tracked for potential late retraction."""

    shard_id: str
    batch_id: str
    rule_epoch: str
    status: str
    pre_weights: tuple[float, ...]
    records_payload: list[dict[str, Any]]
    retract_reason: str
    updated_at: str
    reduction_json: str = ""


@dataclass(frozen=True)
class ArchiveSnapshot:
    """Read-only summary of archive state across rule epochs, checkpoints, and shards."""

    journal_mode: str
    rule_epochs: tuple[RuleEpochRecord, ...]
    checkpoints: tuple[WeightCheckpoint, ...]
    active_shards: tuple[str, ...]
    retracted_shards: tuple[str, ...]
    batch_count: int


@dataclass(frozen=True)
class RetryLedgerEntry:
    """Retry accounting for one batch_id: at most one out-of-order retransmission is honored."""

    batch_id: str
    original_digest: str
    retry_digest: str | None
    retry_count: int
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "original_digest": self.original_digest,
            "retry_digest": self.retry_digest,
            "retry_count": self.retry_count,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class EpochFence:
    """Monotonic per-rule-epoch board fence bumped whenever a revision supersedes prior boards."""

    rule_epoch: str
    fence_revision: int
    current_checkpoint_revision: int
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_epoch": self.rule_epoch,
            "fence_revision": self.fence_revision,
            "current_checkpoint_revision": self.current_checkpoint_revision,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class BoardValidityVerdict:
    """Adjudication of whether a leaderboard produced under an older fence is still usable."""

    rule_epoch: str
    board_fence_revision: int
    latest_fence_revision: int
    current_checkpoint_revision: int
    usable: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_epoch": self.rule_epoch,
            "board_fence_revision": self.board_fence_revision,
            "latest_fence_revision": self.latest_fence_revision,
            "current_checkpoint_revision": self.current_checkpoint_revision,
            "usable": self.usable,
            "reason": self.reason,
        }

"""Tests for single-shot out-of-order retry accounting and epoch-fence board adjudication."""

from __future__ import annotations

import unittest

from wreck_peg_rank.hull_archive import (
    EpochFenceConflictError,
    HullArchiveStore,
    RetryExhaustedError,
    compute_payload_digest,
)
from wreck_peg_rank.soak_ranker import load_ranker_config


class TestRetryLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.store = HullArchiveStore(":memory:")
        self.store.register_rule_epoch(load_ranker_config("peg-v2.1"))

    def tearDown(self) -> None:
        self.store.close()

    def test_first_submission_opens_ledger_without_consuming_retry(self) -> None:
        digest = compute_payload_digest({"v": 1})
        entry = self.store.admit_retry("batch-A", digest)
        self.assertEqual(entry.retry_count, 0)
        self.assertIsNone(entry.retry_digest)
        self.assertEqual(entry.original_digest, digest)

    def test_one_out_of_order_retry_is_honored_second_is_rejected(self) -> None:
        d1 = compute_payload_digest({"v": 1})
        d2 = compute_payload_digest({"v": 2})
        d3 = compute_payload_digest({"v": 3})

        first = self.store.admit_retry("batch-B", d1)
        self.assertEqual(first.retry_count, 0)

        retry = self.store.admit_retry("batch-B", d2)
        self.assertEqual(retry.retry_count, 1)
        self.assertEqual(retry.retry_digest, d2)

        with self.assertRaises(RetryExhaustedError):
            self.store.admit_retry("batch-B", d3)

        # The ledger stays pinned at one consumed retry after rejection.
        self.assertEqual(self.store.get_retry_entry("batch-B").retry_count, 1)

    def test_retry_budget_is_per_batch_id(self) -> None:
        d1 = compute_payload_digest({"k": "x"})
        d2 = compute_payload_digest({"k": "y"})
        self.store.admit_retry("batch-X", d1)
        self.store.admit_retry("batch-Y", d1)
        self.assertEqual(self.store.admit_retry("batch-X", d2).retry_count, 1)
        # batch-Y still has its own untouched retry budget.
        self.assertEqual(self.store.admit_retry("batch-Y", d2).retry_count, 1)


class TestEpochFence(unittest.TestCase):
    def setUp(self) -> None:
        self.store = HullArchiveStore(":memory:")
        self.store.register_rule_epoch(load_ranker_config("peg-v2.1"))

    def tearDown(self) -> None:
        self.store.close()

    def test_new_rule_epoch_starts_at_fence_zero(self) -> None:
        fence = self.store.get_epoch_fence("peg-v2.1")
        assert fence is not None
        self.assertEqual(fence.fence_revision, 0)
        self.assertEqual(fence.current_checkpoint_revision, 0)

    def test_board_at_current_fence_is_usable_superseded_board_is_stale(self) -> None:
        verdict_fresh = self.store.adjudicate_board("peg-v2.1", 0)
        self.assertTrue(verdict_fresh.usable)
        self.assertEqual(verdict_fresh.reason, "current_fence_board_usable")

        bumped = self.store.bump_epoch_fence("peg-v2.1", current_checkpoint_revision=3)
        self.assertEqual(bumped.fence_revision, 1)
        self.assertEqual(bumped.current_checkpoint_revision, 3)

        verdict_stale = self.store.adjudicate_board("peg-v2.1", 0)
        self.assertFalse(verdict_stale.usable)
        self.assertEqual(verdict_stale.reason, "superseded_by_newer_revision_board_stale")
        verdict_new = self.store.adjudicate_board("peg-v2.1", 1)
        self.assertTrue(verdict_new.usable)

    def test_fence_is_monotonic_under_repeated_conflicts(self) -> None:
        self.store.bump_epoch_fence("peg-v2.1", 1)
        self.store.bump_epoch_fence("peg-v2.1", 2)
        third = self.store.bump_epoch_fence("peg-v2.1", 4)
        self.assertEqual(third.fence_revision, 3)
        self.assertEqual(third.current_checkpoint_revision, 4)

    def test_checkpoint_sync_does_not_advance_fence_number(self) -> None:
        self.store.bump_epoch_fence("peg-v2.1", 2)
        synced = self.store.sync_epoch_fence_checkpoint("peg-v2.1", 5)
        self.assertEqual(synced.fence_revision, 1)
        self.assertEqual(synced.current_checkpoint_revision, 5)

    def test_unknown_fence_or_future_revision_rejected(self) -> None:
        with self.assertRaises(KeyError):
            self.store.adjudicate_board("peg-unknown", 0)
        with self.assertRaises(EpochFenceConflictError):
            self.store.adjudicate_board("peg-v2.1", 99)


if __name__ == "__main__":
    unittest.main()

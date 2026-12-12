"""Tests for the new hard admission gates: frozen bath, PEG MW violation, zero duration."""

from __future__ import annotations

import unittest

from wreck_peg_rank.decay_gate import DecayGatePolicy, apply_decay_gate, evaluate_vector_gate
from wreck_peg_rank.polymer_norm import build_epoch_norm_profile, normalize_batch
from wreck_peg_rank.timber_intake import TimberPlanRecord, clip_and_mask_batch


def _build_vector(**overrides):
    fields = dict(
        specimen_id="S1",
        plan_code="PEG-1500",
        tank_slot="TANK-01-S1",
        desalt_hours=80.0,
        max_moisture_pct=280.0,
        basic_density_g_cm3=0.34,
        peg_molecular_weight=1500.0,
        bath_temp_c=42.0,
        bath_conc_pct=32.0,
        soak_duration_h=180.0,
        chloride_ppm=95.0,
    )
    fields.update(overrides)
    rec = TimberPlanRecord(**fields)
    masked, _ = clip_and_mask_batch([rec], keep_masked=True)
    vecs, _ = normalize_batch(masked, build_epoch_norm_profile("peg-v2.1"))
    return vecs[0]


class TestHardAdmissionGates(unittest.TestCase):
    def test_frozen_bath_liquor_is_quarantined(self) -> None:
        for temp in (-5.0, -0.01, 0.0):
            with self.subTest(temp=temp):
                gated = evaluate_vector_gate(_build_vector(bath_temp_c=temp))
                self.assertEqual(gated.gate_status, "quarantined")
                self.assertEqual(gated.reason, "bath_liquor_frozen")
                self.assertEqual(gated.gate_weight, 0.0)
                self.assertFalse(gated.active_for_reduction)

    def test_peg_molecular_weight_outside_grade_window_is_quarantined(self) -> None:
        gated_hi = evaluate_vector_gate(_build_vector(peg_molecular_weight=50000.0))
        gated_lo = evaluate_vector_gate(_build_vector(peg_molecular_weight=100.0))
        self.assertEqual(gated_hi.reason, "peg_molecular_weight_violation")
        self.assertEqual(gated_lo.reason, "peg_molecular_weight_violation")
        self.assertEqual(gated_hi.gate_status, "quarantined")
        self.assertEqual(gated_lo.gate_status, "quarantined")

    def test_boundary_molecular_weights_are_accepted(self) -> None:
        policy = DecayGatePolicy()
        gated_min = evaluate_vector_gate(
            _build_vector(peg_molecular_weight=policy.peg_molecular_weight_min_da)
        )
        gated_max = evaluate_vector_gate(
            _build_vector(peg_molecular_weight=policy.peg_molecular_weight_max_da)
        )
        self.assertNotEqual(gated_min.reason, "peg_molecular_weight_violation")
        self.assertNotEqual(gated_max.reason, "peg_molecular_weight_violation")

    def test_zero_or_negative_soak_duration_is_quarantined(self) -> None:
        for duration in (0.0, -10.0):
            with self.subTest(duration=duration):
                gated = evaluate_vector_gate(_build_vector(soak_duration_h=duration))
                self.assertEqual(gated.gate_status, "quarantined")
                self.assertEqual(gated.reason, "zero_or_negative_soak_duration")
                self.assertFalse(gated.active_for_reduction)

    def test_missing_measurements_remain_eligible_for_evaluation(self) -> None:
        # None and sentinel values represent absent sensors and must not trip hard gates.
        for overrides in (
            {"bath_temp_c": None},
            {"peg_molecular_weight": None},
            {"soak_duration_h": None},
            {"bath_temp_c": -999.0, "peg_molecular_weight": -9999.0, "soak_duration_h": -1.0},
        ):
            with self.subTest(overrides=overrides):
                gated = evaluate_vector_gate(_build_vector(**overrides))
                self.assertNotEqual(gated.gate_status, "quarantined")
                self.assertTrue(gated.active_for_reduction)

    def test_hard_gated_records_never_reach_ranking_or_weights(self) -> None:
        good = TimberPlanRecord(
            specimen_id="GOOD", plan_code="PEG-1500", tank_slot="T1", desalt_hours=80.0,
            max_moisture_pct=280.0, basic_density_g_cm3=0.34, peg_molecular_weight=1500.0,
            bath_temp_c=42.0, bath_conc_pct=32.0, soak_duration_h=180.0, chloride_ppm=95.0,
        )
        bad_records = [
            TimberPlanRecord(
                specimen_id="FROZEN", plan_code="PEG-400", tank_slot="T2", desalt_hours=80.0,
                max_moisture_pct=280.0, basic_density_g_cm3=0.34, peg_molecular_weight=400.0,
                bath_temp_c=-12.0, bath_conc_pct=32.0, soak_duration_h=180.0, chloride_ppm=95.0,
            ),
            TimberPlanRecord(
                specimen_id="BIG-MW", plan_code="PEG-9999", tank_slot="T3", desalt_hours=80.0,
                max_moisture_pct=280.0, basic_density_g_cm3=0.34, peg_molecular_weight=99999.0,
                bath_temp_c=42.0, bath_conc_pct=32.0, soak_duration_h=180.0, chloride_ppm=95.0,
            ),
            TimberPlanRecord(
                specimen_id="ZERO-D", plan_code="PEG-4000", tank_slot="T4", desalt_hours=80.0,
                max_moisture_pct=280.0, basic_density_g_cm3=0.34, peg_molecular_weight=4000.0,
                bath_temp_c=42.0, bath_conc_pct=32.0, soak_duration_h=0.0, chloride_ppm=95.0,
            ),
        ]
        masked, _ = clip_and_mask_batch([good, *bad_records], keep_masked=True)
        vecs, _ = normalize_batch(masked, build_epoch_norm_profile("peg-v2.1"))
        gated, report = apply_decay_gate(vecs)
        self.assertEqual(report.quarantined_count, 3)
        ranked_keys = {
            (g.vector.specimen_id) for g in gated if g.active_for_reduction
        }
        self.assertEqual(ranked_keys, {"GOOD"})
        reasons = {g.vector.specimen_id: g.reason for g in gated if not g.active_for_reduction}
        self.assertEqual(
            reasons,
            {
                "FROZEN": "bath_liquor_frozen",
                "BIG-MW": "peg_molecular_weight_violation",
                "ZERO-D": "zero_or_negative_soak_duration",
            },
        )


if __name__ == "__main__":
    unittest.main()

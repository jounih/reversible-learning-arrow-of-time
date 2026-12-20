"""Independent pytest verification suite for Probe 1710."""

from __future__ import annotations

import importlib
import math

import numpy as np

from papers.clock_wake.run import F, active

p1710 = importlib.import_module("analysis.1710_reversible_learning_arrow_of_time")


def test_quarter_turn_gate_bijection_and_corners():
    """Exhaustively verify the 2-bit quarter-turn gate bijection on {0,1}^2."""
    def fwd(act: bool, h: bool, z: bool) -> tuple[bool, bool]:
        return (z, not h) if act else (h, z)

    def inv(act: bool, h_p: bool, z_p: bool) -> tuple[bool, bool]:
        return (not z_p, h_p) if act else (h_p, z_p)

    for act in (False, True):
        imgs = set()
        for h in (False, True):
            for z in (False, True):
                out = fwd(act, h, z)
                imgs.add(out)
                assert inv(act, *out) == (h, z)
                assert fwd(act, *inv(act, h, z)) == (h, z)
        assert len(imgs) == 4

    # Four thermodynamic corners when act = True:
    assert fwd(True, True, False) == (False, False)   # learn with 0 exhaust
    assert fwd(True, False, False) == (False, True)   # confirm + 1 bit exhaust
    assert fwd(True, False, True) == (True, True)     # hot bath erases learned bit
    assert fwd(True, True, True) == (True, False)     # hot bath blocks learning


def test_suite1_closed_patch_erasure_and_theorem1_orders():
    s1 = p1710.run_suite_1()
    assert s1["learned_ticks_post_64"] == 32
    assert s1["total_post_64"] == 60
    assert abs(s1["duty_cycle_4_periods_68"] - 0.5) < 1e-12
    # All finite-patch permutation orders must be powers of 2 dividing 2^L
    assert len(s1["patch_orders"]) == 4
    for po in s1["patch_orders"]:
        assert po["divides_2L"] is True
        assert po["order"] > 0 and (po["order"] & (po["order"] - 1)) == 0
        assert po["bound_2L"] % po["order"] == 0


def test_suite2_cold_exhaust_escape_refinement_and_rewind():
    s2 = p1710.run_suite_2()
    assert s2["w"] == 12 and s2["ticks"] == 4096
    assert len(s2["per_period"]) == 6
    for row in s2["per_period"]:
        assert row["cold_ref_retention"] == 1.0
        assert row["cold_forecast_exact"] is True
        assert row["exhaust_bits_col_k"] == row["n_active_confirmations"]
        assert row["rewind_road_errors"] == 0
        assert row["rewind_bath_errors"] == 0
        # Codex closed XOR oscillates near 50% under repeated confirmations
        assert 0.45 <= row["closed_xor_ref_retention"] <= 0.55

    assert s2["refinement"]["tick5_ref"] == 2
    assert s2["refinement"]["post_tick6_locked_col1"] is True
    assert s2["refinement"]["exhaust_bits_col1"] == 30
    assert s2["refinement"]["rewind_exact"] is True
    assert s2["random_stress_rewind_errors"] == 0


def test_hot_bath_erases_learned_mark_and_rewinds():
    """Independently verify that injecting z_in = 1 at an active confirmation erases h_k."""
    w, ticks = 6, 16
    drive = p1710.striped_drive(w)
    ev = p1710.events_from_marks(ticks, {4, 8, 12, 16})
    roads_init = np.ones((2, w), np.bool_)
    bath = np.zeros((ticks, 3, w), np.bool_)
    # Cold at t=4 (learns col 2), then HOT (z=1) at active confirmation t=12 (index 11)
    bath[11, 2, 2] = True
    first, roads_f, exhaust, _ = p1710.sheet_bijective_fwd(
        roads_init, ev, drive, F, active, bath
    )
    # Learned on t=5..12 (indices 4..11), ERASED at t=13 (index 12) after hot hit at t=12!
    assert bool((first[4:12, 0] == 2).all())
    assert int(first[12, 0]) != 2
    assert bool(exhaust[11, 2, 2]) is True
    roads_rec, bath_rec = p1710.sheet_bijective_inv(roads_f, exhaust, ev, drive, F, active)
    assert np.array_equal(roads_rec, roads_init)
    assert np.array_equal(bath_rec, bath)


def test_suite3_arrow_of_time_phase_curve():
    s3 = p1710.run_suite_3(n_trials=2000, seed=1710)
    assert s3["max_abs_err"] < 0.015
    curve = {row["q"]: row for row in s3["curve"]}
    assert curve[0.0]["p_learned_emp"] == 1.0
    assert abs(curve[0.0]["free_entropy_cap_exact"] - 1.0) < 1e-12
    assert curve[0.0]["beat_recall_mean"] == 1.0
    assert abs(curve[0.5]["free_entropy_cap_exact"]) < 1e-12
    assert abs(curve[0.5]["thermal_mi_exact"]) < 1e-12
    # Monotonic decay of free-entropy capacity & thermal MI with q
    qs = sorted(curve.keys())
    for q_a, q_b in zip(qs[:-1], qs[1:]):
        assert curve[q_a]["free_entropy_cap_exact"] > curve[q_b]["free_entropy_cap_exact"]
        assert curve[q_a]["thermal_mi_exact"] > curve[q_b]["thermal_mi_exact"]


def test_suite4_exact_entropy_conservation_and_landauer_cost():
    s4 = p1710.run_suite_4()
    for name in ("d1_full16", "d4_full16", "d4_unblocked4"):
        block = s4[name]
        h_target = block["H_init_roads"] + block["H_bath_in"]
        for cp in block["checkpoints"]:
            assert abs(cp["H_joint"] - h_target) < 1e-14
            assert cp["H_exhaust"] >= (block["H_init_roads"] - cp["H_roads"]) - 1e-14
            # Subadditivity check: H(roads) + H(exhaust) >= H(joint)
            assert cp["H_roads"] + cp["H_exhaust"] >= cp["H_joint"] - 1e-14

    cp1_d1 = s4["d1_full16"]["checkpoints"][0]
    assert math.isclose(cp1_d1["H_hk"], 0.0, abs_tol=1e-14)
    assert cp1_d1["H_exhaust"] >= 1.0 - 1e-14
    cp2_d1 = s4["d1_full16"]["checkpoints"][1]
    assert math.isclose(cp2_d1["H_roads"], 0.0, abs_tol=1e-14)
    assert math.isclose(cp2_d1["H_exhaust"], 4.0, abs_tol=1e-14)

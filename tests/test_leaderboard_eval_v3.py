"""Checks for the v3 evaluation scripts (CPU, no policy needed except the last, optional test).

    python -m pytest tests/test_leaderboard_eval_v3.py -q

* ``_stability``: fall rule and angle signs, Wilson interval, gait from wheel
  contacts (trot, gallop, bounce, chatter, rolling), near-fall episodes, fall
  forensics (precursors relative to the rollout's own baseline).
* ``leaderboard_eval_dhav1w``: ladder speeds, suite composition and gating,
  scenes long enough for the runs, worlds, the braking driver, ladder summary,
  stability vs readiness scoring.
* ``stall_guard`` and ``stride_diag_dhav1w.gait_gate`` on synthetic results.
* optional: one short real rollout through the harness when
  ``LB_TEST_POLICY`` points at a ``model_<N>_jit.pt`` with its ``params/``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import _stability as stab  # noqa: E402
import leaderboard_eval_dhav1w as lb  # noqa: E402
import stride_diag_dhav1w as sd  # noqa: E402

DT = 0.001


# --------------------------------------------------------------------------- #
# _stability
# --------------------------------------------------------------------------- #
def _rot_x(a):
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def _rot_y(a):
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def test_roll_pitch_signs_and_fall_rule():
    r, p = stab.roll_pitch(_rot_x(math.radians(30)))
    assert math.isclose(math.degrees(r), 30, abs_tol=1e-6) and abs(p) < 1e-9
    r, p = stab.roll_pitch(_rot_y(math.radians(20)))          # +pitch = nose down
    assert math.isclose(math.degrees(p), 20, abs_tol=1e-6)
    assert stab.attitude_fall(math.radians(69.9), 0.0) is None
    assert "roll" in stab.attitude_fall(math.radians(70.0), 0.0)
    assert "right side down" in stab.attitude_fall(math.radians(75), 0.0)
    assert "nose up" in stab.attitude_fall(0.0, math.radians(-72))


def test_wilson_interval():
    p, lo, hi = stab.wilson(8, 8)
    assert p == 1.0 and hi == 1.0 and 0.6 < lo < 0.7          # 8/8 still allows ~32 % failures
    p, lo, hi = stab.wilson(12, 12)
    assert 0.7 < lo < 0.8
    assert all(math.isnan(v) for v in stab.wilson(0, 0))


def _pulses(T, period, width, phase, dt=DT):
    t = np.arange(0, T, dt)
    return (((t - phase) % period) < width)


def test_contact_gait_trot_and_gallop_and_rolling():
    T = 6.0
    # trot: diagonal pairs together, 0.12 s contact every 0.25 s
    fl = _pulses(T, 0.25, 0.12, 0.0); fr = _pulses(T, 0.25, 0.12, 0.125)
    g = stab.contact_gait(np.stack([fl, fr, fr, fl], 1), DT)
    assert g["gait"] == "trot" and g["diag_corr"] > 0.9
    assert math.isclose(g["strides_per_s"], 4.0, abs_tol=0.3) and g["bounce_share"] == 0.0
    # gallop: one wheel at a time, 32 ms contacts, 4.5 Hz (the S4 top-speed gait)
    per = 1 / 4.5
    con = np.stack([_pulses(T, per, 0.032, k * per / 4) for k in (0, 2, 1, 3)], 1)
    g = stab.contact_gait(con, DT)
    assert g["gait"].startswith("gallop") and g["flight_share"] > 0.3
    assert math.isclose(g["strides_per_s"], 4.5, abs_tol=0.3) and g["bounce_share"] == 0.0
    assert g["contact_ms_p50"] == pytest.approx(32, abs=1.5) and g["air_ms_p50"] > 150
    # rolling: always down
    g = stab.contact_gait(np.ones((5000, 4), bool), DT)
    assert g["gait"] == "rolling" and g["strides_per_s"] == 0.0 and g["bounce_share"] is None


def test_contact_gait_bounce_and_chatter():
    T = 6.0
    t = np.arange(0, T, DT)
    # strides at 4 Hz, each landing bounces: 20 ms contact, 20 ms air, 20 ms contact
    base = ((t % 0.25) < 0.02) | (((t % 0.25) >= 0.04) & ((t % 0.25) < 0.06))
    g = stab.contact_gait(np.stack([base] * 4, 1), DT)
    assert g["bounces_per_s"] == pytest.approx(4.0, abs=0.3)
    assert g["bounce_share"] == pytest.approx(0.5, abs=0.05)
    # chatter while rolling: 2 ms off every 6 ms, no strides
    ch = (t % 0.006) >= 0.002
    g = stab.contact_gait(np.stack([ch] * 4, 1), DT)
    assert g["chatter_per_s"] > 100 and g["strides_per_s"] == 0.0
    assert g["gait"] == "rolling, contact chatter" and g["bounce_share"] is None


def test_near_fall_episodes():
    t = np.arange(0, 5, 0.02)
    roll = np.where((t > 2) & (t < 2.5), 40.0, 2.0)
    eps = stab.near_fall_episodes(t, roll, np.zeros_like(t), 30.0, x=t * 3, phase=["cruise"] * len(t))
    assert len(eps) == 1 and eps[0]["peak_deg"] == 40.0 and eps[0]["axis"] == "roll"
    assert eps[0]["direction"] == "right side down" and 6.0 <= eps[0]["x_m"] <= 7.6
    att = stab.attitude_summary(t, roll, np.zeros_like(t))
    assert att["margin_to_fall_deg"] == pytest.approx(30.0)


def _synthetic_fall_log(n=300, chronic=True, long_air=False):
    """A galloping rollout (0.18 s swings) that rolls over after a push at t=4.4 s."""
    t = np.arange(n) * 0.02 - 1.0
    roll = np.where(t > 4.4, (t - 4.4) * 200.0, 2.0 * np.sin(t * 20)); roll[-1] = 75.0
    con = np.zeros((n, 4))
    for i in range(4):
        con[:, i] = ((np.arange(n) + 3 * i) % 11) < 2          # down 2 ticks, air 9 ticks (0.18 s)
    if long_air:
        con[-25:, 1] = 0.0                                     # FR off for 0.5 s before the fall
    q = np.zeros((n, 16)); q[:, 2] = -1.5
    if chronic:
        q[::3, 10] = -0.80                                     # RR calf past -0.86 a third of the time
    jr = np.tile([-3.0, 3.0], (16, 1)); jr[2] = jr[6] = jr[10] = jr[14] = (-2.8, -0.86)
    return {"t": t, "x": t * 6.0, "y": np.zeros(n), "z": np.full(n, 0.44), "roll_deg": roll,
            "pitch_deg": np.zeros(n), "vx_b": np.full(n, 6.0), "vy_b": np.zeros(n), "wz_b": np.zeros(n),
            "cmd_vx": np.full(n, 7.0), "cmd_vy": np.zeros(n), "cmd_wz": np.zeros(n),
            "phase": ["settle"] * 50 + ["cruise"] * (n - 50), "con_frac": con, "fn_peak": np.full((n, 4), 400.0),
            "q": q, "sat": np.zeros((n, 16)), "body_hits": [""] * n, "self_hits": np.zeros(n)}, jr


def test_fall_forensics_relative_precursors():
    log, jr = _synthetic_fall_log()
    names = lb.JOINT_NAMES
    fr = stab.fall_forensics(log, joint_names=names, jrange=jr, jlimited=np.ones(16, bool), weight_n=225.0,
                             reason="roll +75 deg >= 70", push_t=4.3, push_dir=-1.0, push_force=250.0,
                             scenario="synthetic")
    assert fr["axis"] == "roll" and fr["how"].startswith("rolled right")
    assert fr["t_onset_s"] == pytest.approx(4.46, abs=0.03) and fr["divergence_s"] == pytest.approx(0.52, abs=0.03)
    txt = fr["narrative"]
    assert "lateral push 250 N toward right" in txt
    assert "airborne" not in txt                       # the normal 0.18 s swing is not a precursor
    assert "(chronic)" in txt and "RR_calf_joint" in txt
    log2, jr = _synthetic_fall_log(long_air=True, chronic=False)
    fr2 = stab.fall_forensics(log2, joint_names=names, jrange=jr, jlimited=np.ones(16, bool), weight_n=225.0,
                              reason="roll", scenario="synthetic2")
    assert any(p.startswith("FR wheel airborne") for p in fr2["precursors"])


# --------------------------------------------------------------------------- #
# leaderboard_eval_dhav1w
# --------------------------------------------------------------------------- #
LIM = {"vx_max": 7.0, "vy_max": 0.5, "wz_max": 1.0, "source": "test"}


def _args(**kw):
    a = argparse.Namespace(quick=False, mc=16, series=12, ladder_step=None, ladder_max=None, ladder_worlds=None,
                           no_stress=False)
    a._limits = dict(lb.LIMITS)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_ladder_speeds():
    vs = lb.ladder_speeds(7.0, 0.5)
    assert vs[0] == 0.5 and vs[-1] == 7.0 and len(vs) == 14 and all(type(v) is float for v in vs)
    assert lb.ladder_speeds(7.0, 0.5, 7.25)[-1] == 7.25


def test_suite_covers_the_problem_statement():
    S = lb.build_suite(LIM, _args())
    names = [s.name for s in S]
    assert len(names) == len(set(names))
    by = {s.name: s for s in S}
    for n in ("dash100", "dash100_pl10", "dash100_stop", "dash100_field", "dash100_s2r", "stand",
              "terrain_curbs_v1", "terrain_blocks_v1.5", "terrain_rough10_v1", "terrain_rough10_v2"):
        assert n in by and by[n].gate, n
    # ladder: every 0.5 m/s to vmax, nominal gated, field reported
    lad = [s for s in S if s.ladder_world == "nominal"]
    assert [s.ladder_v for s in lad] == lb.ladder_speeds(7.0, 0.5) and all(s.gate for s in lad)
    assert all(not s.gate for s in S if s.ladder_world == "field")
    # pushes are the spec's 250 N x 0.1 s, at speed only once the robot is at speed
    pushes = [s for s in S if s.name.startswith("push_")]
    assert {s.push_force for s in pushes} == {250.0} and lb.PUSH_DURATION_S == 0.1
    assert all(s.push_when_steady for s in pushes if not s.name.endswith("_v0"))
    assert any(s.name == "push_L_v6.3" for s in pushes)
    # yaw at 0.9 vmax, payload corners 10 kg / +-7 cm / +14 cm, friction 0.4..1.2
    assert by["yaw_w0.5_v6.3"].program_args["v"] == pytest.approx(6.3)
    pay = [s for s in S if s.name.startswith("payload_com")]
    assert len(pay) == 4 and all(s.payload_kg == 10.0 and abs(s.payload_com[2] - 0.14) < 1e-9 for s in pay)
    assert {s.eff_world().friction for s in S if s.name.startswith("friction_")} == {0.4, 0.6, 1.2}
    assert sum(s.group == "mc" for s in S) == 16 and sum(s.group == "series" for s in S) == 12
    assert all(not s.gate for s in S if s.group in ("stress", "mc", "series"))
    # the stop test brakes at 100 m and holds
    assert by["dash100_stop"].program_args["brake_at"] == 100.0
    q = lb.build_suite(LIM, _args(quick=True, mc=6, series=4))
    assert len(q) < len(S) / 2 and sum(s.group == "mc" for s in q) == 6


def test_scenes_are_long_enough():
    import re
    xml = lb._course_xml("rough:0.1:40:2.5:3")
    xs = [float(m) for m in re.findall(r'name="bump_\d+"[^>]*pos="([-\d.]+) ', xml)]
    assert max(xs) > 39.0 and min(xs) > 0.5                  # the whole 2 m/s x 15 s run is rough
    xml = lb._course_xml("curbs")
    assert xml.count('name="curb_') == 6 and lb.CURB_X[-1] == 18.0
    assert lb._course_xml("blocks:7").count('name="block_') == 90


def test_worlds():
    assert lb.World().describe() == "nominal"
    f0, f1 = lb.field_world(0), lb.field_world(0)
    assert f0 == f1 and "latency 10 ms" in f0.describe() and f0.friction == 0.6
    w = lb._rand_world("x", np.random.default_rng(0))
    assert 0.0 <= w.latency_s <= 0.02 and len(w.motor_scale) == lb.NUM_JOINTS
    sc = lb.Scenario("a", "gate", friction=0.4)
    assert sc.eff_world().friction == 0.4                    # v1 alias still works


def test_dash_program_brakes_and_ends():
    sc = lb.Scenario("d", "speed", program="dash", program_args={"brake_at": 100.0, "hold": 1.0})
    f = lb.command_program(sc, LIM)
    s = {"x": 50.0, "y": 0.0, "heading": 0.0, "vx_world": 6.0}
    assert f(5.0, s)[0] == pytest.approx(7.0) and "phase" not in s
    s["x"] = 100.5
    f(15.0, s)
    assert s["phase"] == "braking"
    assert f(15.3, s)[0] == pytest.approx(0.0) and "end" not in s
    f(16.1, s)
    assert s.get("end")


def _res(name, group, gate=False, status="PASS", **kw):
    r = {"name": name, "group": group, "gate": gate, "status": status, "fell": False, "dnf": False,
         "self_contacts": 0, "self_top_pair": None, "fail_reasons": [], "warn_reasons": [], "ladder_world": None,
         "ladder_v": None, "tracks": True, "vx_mean": 1.0, "near_fall_episodes": []}
    r.update(kw)
    return r


def test_ladder_summary_counts_up_from_the_bottom():
    rs = [_res(f"ladder_nominal_v{v}", "ladder", True, "PASS", ladder_world="nominal", ladder_v=v, vx_mean=v)
          for v in (1.0, 2.0, 3.0, 4.0)]
    rs[2].update(status="WARN", warn_reasons=["roll steadiness"])
    rs[3].update(status="FAIL", fail_reasons=["no near-fall"], tracks=False, vx_mean=3.2)
    s = lb.ladder_summary(rs, "nominal")
    assert s["stable_up_to"] == 3.0 and s["clean_up_to"] == 2.0 and s["tracks_up_to"] == 3.0
    assert s["first_fail"]["v"] == 4.0 and s["top_achieved"] == pytest.approx(3.2)


def test_stability_counts_gate_only_but_readiness_sees_self_contacts():
    rs = [_res("dash100", "speed", True, top_speed_1s=6.5, finish_s=17.1, cot_energy=0.7),
          _res("series_00", "series", False, "FAIL", self_contacts=50, self_top_pair="FR_wheel | RR_wheel",
               finish_s=20.0)]
    S = lb.score(rs, LIM, dict(lb.DEFAULT_WEIGHTS), dict(lb.LIMITS), 7.0)
    assert S["leaderboard"]["stability_met"] and S["sim_score"] > 0
    assert not S["readiness"]["self_collision_free"] and not S["readiness"]["ready"]
    assert S["series"]["n"] == 1 and S["series"]["self_contact_runs"] == 1
    rs.append(_res("push_L_v6.3", "gate", True, "FAIL", fell=True, fail_reasons=["no fall: roll"]))
    S = lb.score(rs, LIM, dict(lb.DEFAULT_WEIGHTS), dict(lb.LIMITS), 7.0)
    assert not S["leaderboard"]["stability_met"] and S["sim_score"] == 0.0
    assert S["gate_failures"][0]["scenario"] == "push_L_v6.3" and len(S["falls"]) == 1


# --------------------------------------------------------------------------- #
# stall_guard, stride_diag gait gate
# --------------------------------------------------------------------------- #
def _write_results(tmp_path, scenarios, gate_failures=()):
    d = tmp_path / "lbres"
    d.mkdir()
    S = {"leaderboard": {"top_speed_mps": 6.5, "dash_100m_s": 17.1, "gate_passed": "10/10", "stability_met": True},
         "gate_failures": list(gate_failures), "self_contact_runs": [], "ladder": {}}
    (d / "results.json").write_text(json.dumps({"limits": LIM, "score": S, "scenarios": scenarios}), encoding="utf-8")
    return d


def test_stall_guard(tmp_path):
    rows = [{"name": "dash100", "group": "speed", "top_speed_1s": 6.5, "vx_mean": 6.0, "cmd_vx": 7.0},
            {"name": "ladder_nominal_v7", "group": "ladder", "ladder_v": 7.0, "vx_mean": 6.4, "cmd_vx": 7.0},
            {"name": "ladder_nominal_v3", "group": "ladder", "ladder_v": 3.0, "vx_mean": 2.9, "cmd_vx": 3.0}]
    ok = subprocess.run([sys.executable, str(ROOT / "scripts" / "stall_guard.py"), str(_write_results(tmp_path, rows))],
                        capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout          # 6.4 at a 7.0 rung is fine: the policy tops out at 6.5
    rows[2]["vx_mean"] = 0.1
    (tmp_path / "lbres" / "results.json").unlink(); (tmp_path / "lbres").rmdir()
    bad = subprocess.run([sys.executable, str(ROOT / "scripts" / "stall_guard.py"), str(_write_results(tmp_path, rows))],
                         capture_output=True, text=True)
    assert bad.returncode == 1 and "STALL" in bad.stdout


def test_stride_diag_gait_gate():
    good = {"fell": False, "self_contacts": 0, "max_tilt_deg": 8.0,
            "gait": {"swing_lift": {"all_p50": 0.06}, "vy_mean": 0.02, "roll_mean_deg": 0.5, "diag_corr": 0.4,
                     "bounce_share": 0.1, "roll_std_deg": 1.0, "rear_calf_past_stop_share": 0.0,
                     "rear_stance_skid": 0.3}}
    g = sd.gait_gate({"dash": good})
    assert g["pass"], g
    bad = json.loads(json.dumps(good)); bad["gait"]["diag_corr"] = -0.05; bad["gait"]["rear_calf_past_stop_share"] = 0.1
    g = sd.gait_gate({"dash": bad})
    assert not g["pass"] and not g["checks"]["dash_diag_corr>=0.2"]
    assert sd.gait_gate({"dash": bad}, {"diag_corr_min": -1.0, "rear_calf_past_max": 0.2})["pass"]


# --------------------------------------------------------------------------- #
# optional: one short real rollout
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not os.environ.get("LB_TEST_POLICY"), reason="set LB_TEST_POLICY=<model_N_jit.pt> to run")
def test_short_rollout_through_the_harness():
    lb._worker_init(os.environ["LB_TEST_POLICY"], "auto")
    sc = lb.Scenario("t", "ladder", program="ramp", program_args={"v": 2.0}, duration=3.0, transient=1.0,
                     ladder_v=2.0, world=lb.field_world(0))
    log = lb.run(sc, lb._RT, LIM)
    assert len(log["t"]) == 200 and log["con_hi"].size > 1000 and log["latency_steps"] == 20
    m = lb.metrics(sc, log)
    assert m["status"] in ("PASS", "WARN", "FAIL") and "gait" in m and m["checks"]

"""Suite construction and scoring of scripts/leaderboard_eval_dhav1w.py (no MuJoCo rollouts)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
pytest.importorskip("mujoco")
import leaderboard_eval_dhav1w as lb  # noqa: E402

LIM = {"vx_max": 4.0, "vy_max": 1.0, "wz_max": 1.0, "source": "test"}


def test_suite_covers_every_judged_item():
    names = [s.name for s in lb.build_suite(LIM, quick=False, mc=4, sweep_beyond=False)]
    for prefix in ("dash100", "dash100_pl10", "sweep_vx_", "stand", "payload_com_", "push_L_", "push_R_",
                   "friction_", "terrain_uneven10", "terrain_curbs", "terrain_blocks", "yaw_speed_",
                   "slalom", "track_", "mc_"):
        assert any(n.startswith(prefix) for n in names), prefix
    assert len(names) == len(set(names))
    pushes = [s for s in lb.build_suite(LIM, False, 0, False) if s.push_at is not None]
    assert pushes and lb.PUSH_FORCE_N == 250.0 and lb.PUSH_DURATION_S == 0.1
    coms = [s.payload_com for s in lb.build_suite(LIM, False, 0, False) if s.name.startswith("payload_com_")]
    assert (0.07, 0.0, 0.14) in coms and (0.0, -0.07, 0.14) in coms


def test_quick_is_smaller_and_sweep_respects_deploy_limit():
    full = lb.build_suite(LIM, False, 0, False)
    quick = lb.build_suite(LIM, True, 0, False)
    assert len(quick) < len(full)
    low = lb.build_suite({**LIM, "vx_max": 2.0}, False, 0, False)
    assert max(s.cmd[0] for s in low if s.name.startswith("sweep_vx_")) <= 2.0
    beyond = lb.build_suite({**LIM, "vx_max": 2.0}, False, 0, True)
    assert max(s.cmd[0] for s in beyond if s.name.startswith("sweep_vx_")) == 5.0


def _r(name, group, gate=False, fell=False, **kw):
    return {"name": name, "group": group, "gate": gate, "fell": fell, "self_contacts": 0, **kw}


def test_one_gate_fall_zeroes_the_score_and_fails_stability():
    base = [_r("dash100", "speed", True, top_speed_1s=3.2, finish_s=32.0, avg_speed_100m=3.1, cot_energy=0.45),
            _r("stand", "gate", True), _r("sweep_vx_3", "speed", cmd_vx=3.0, vx_mean=3.05)]
    ok = lb.score(base, LIM, lb.DEFAULT_WEIGHTS)
    assert ok["leaderboard"]["stability_met"] and ok["sim_score"] > 0
    bad = lb.score(base + [_r("push_L_v0", "gate", True, fell=True)], LIM, lb.DEFAULT_WEIGHTS)
    assert not bad["leaderboard"]["stability_met"] and bad["sim_score"] == 0.0
    assert bad["gate_failures"] == ["push_L_v0"]
    sc = lb.score([{**base[0]}, {**base[1], "self_contacts": 3}], LIM, lb.DEFAULT_WEIGHTS)
    assert not sc["leaderboard"]["stability_met"]


def test_trap_a_warning():
    res = [_r("dash100", "speed", True, top_speed_1s=0.5, finish_s=200.0),
           _r("sweep_vx_0.5", "speed", cmd_vx=0.5, vx_mean=0.5)]
    s = lb.score(res, {**LIM, "vx_max": 0.5}, lb.DEFAULT_WEIGHTS)
    assert any("lin_vel_x max" in w for w in s["warnings"])


# --------------------------------------------------------------------------- #
# v2 fixes
# --------------------------------------------------------------------------- #
def test_dnf_and_stuck_terrain_fail_the_gate():
    base = [_r("dash100", "speed", True, top_speed_1s=3.2, finish_s=32.0, avg_speed_100m=3.1, cot_energy=0.45),
            _r("stand", "gate", True)]
    assert lb.score(base, LIM, lb.DEFAULT_WEIGHTS)["leaderboard"]["stability_met"]
    dnf = lb.score(base + [_r("dash100_pl10", "speed", True, dnf=True, forward_progress_m=12.0)],
                   LIM, lb.DEFAULT_WEIGHTS)
    assert not dnf["leaderboard"]["stability_met"] and dnf["gate_failures"] == ["dash100_pl10"]
    assert "DNF" in dnf["gate_failure_reasons"]["dash100_pl10"]
    stuck = _r("terrain_curbs_v1", "gate", True, scene="curbs", progress_ratio=0.17, forward_progress_m=4.0,
               commanded_distance_m=24.0, curbs_total=6, curbs_cleared=0)
    s = lb.score(base + [stuck], LIM, lb.DEFAULT_WEIGHTS)
    assert s["gate_failures"] == ["terrain_curbs_v1"] and "stuck" in s["gate_failure_reasons"]["terrain_curbs_v1"]
    # enough distance but the last curb not crossed -> still a failure
    short = {**stuck, "progress_ratio": 0.72, "curbs_cleared": 5}
    assert "curb 6" in lb.score(base + [short], LIM, lb.DEFAULT_WEIGHTS)["gate_failure_reasons"]["terrain_curbs_v1"]
    ok = {**stuck, "progress_ratio": 0.9, "curbs_cleared": 6, "obstacle_contact_ticks": 50}
    assert lb.score(base + [ok], LIM, lb.DEFAULT_WEIGHTS)["leaderboard"]["stability_met"]
    # stricter threshold from the CLI
    assert not lb.score(base + [ok], LIM, lb.DEFAULT_WEIGHTS, min_progress=0.95)["leaderboard"]["stability_met"]


def test_cot_mode_selects_the_definition():
    d = _r("dash100", "speed", True, top_speed_1s=3.0, finish_s=34.0, cot_energy=0.6, cot_energy_pos=0.2)
    a = lb.score([d], LIM, lb.DEFAULT_WEIGHTS, cot_mode="abs")["components"]["cot"]
    p = lb.score([d], LIM, lb.DEFAULT_WEIGHTS, cot_mode="pos")["components"]["cot"]
    assert a == pytest.approx(0.5) and p == pytest.approx(1.0)


@pytest.mark.parametrize("ymax,wmax", [(0.5, 0.5), (0.5, 1.0), (1.0, 0.5), (1.0, 1.5), (0.3, 0.3)])
@pytest.mark.parametrize("quick", [False, True])
def test_no_duplicate_scenarios_and_commands_within_limits(ymax, wmax, quick):
    suite = lb.build_suite({**LIM, "vy_max": ymax, "wz_max": wmax}, quick, 2, False)
    names = [s.name for s in suite]
    assert len(names) == len(set(names)), [n for n in names if names.count(n) > 1]
    trk = [s.cmd for s in suite if s.group == "tracking"]
    assert len(trk) == len(set(trk))
    assert all(abs(c[1]) <= ymax + 1e-9 and abs(c[2]) <= wmax + 1e-9 for c in trk)
    yaw_w = [s.program_args["w"] for s in suite if s.name.startswith("yaw_speed_")]
    assert len(yaw_w) == len(set(yaw_w)) and all(w <= wmax for w in yaw_w)


def test_every_curb_is_reachable_and_blocks_hold_heading():
    suite = {s.name: s for s in lb.build_suite(LIM, False, 0, False)}
    c = suite["terrain_curbs_v1"]
    reach = c.cmd[0] * c.duration
    assert max(lb.CURB_X) + lb.CURB_CLEAR_M < 0.8 * reach        # slack for imperfect tracking
    b = suite["terrain_blocks_v1.5"]
    assert b.program == "line" and b.cmd is None
    assert lb.commanded_distance(b) == pytest.approx(1.5 * (20.0 - 0.25))
    f = lb.command_program(b, LIM)
    # robot off to the left and heading straight: the driver turns it back (right)
    assert f(5.0, {"x": 5.0, "y": 1.0, "heading": 0.0, "vx_world": 1.5})[2] < 0
    xml = lb._course_scene("blocks").read_text()
    import re
    ys = [float(y) for y in re.findall(r'name="block_\d+"[^>]*pos="[-\d.]+ ([-\d.]+) ', xml)]
    assert len(ys) == 90 and max(abs(y) for y in ys) <= lb.BLOCKS_Y + 1e-6


def test_fall_rule_is_pitch_or_roll_not_total_tilt():
    import math
    import numpy as np

    def rot(roll, pitch):
        r, p = math.radians(roll), math.radians(pitch)
        Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
        Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
        return Ry @ Rx
    r_, p_, t_ = lb.roll_pitch_tilt_deg(rot(60, 60))
    assert r_ == pytest.approx(60, abs=1e-6) and p_ == pytest.approx(60, abs=1e-6) and t_ > 70
    assert not lb.is_fall_attitude(r_, p_)                      # tilt ~75 deg, but neither axis hits 70
    assert lb.is_fall_attitude(*lb.roll_pitch_tilt_deg(rot(71, 0))[:2])
    assert lb.is_fall_attitude(*lb.roll_pitch_tilt_deg(rot(0, -71))[:2])
    assert lb.is_fall_attitude(*lb.roll_pitch_tilt_deg(rot(180, 0))[:2])   # upside down


def _fake_log(t, fell=False, fell_at=None, n=16):
    import numpy as np
    k = len(t)
    z = np.zeros(k)
    log = {key: z.copy() for key in ("x", "y", "z", "x_abs", "heading", "vx_b", "vy_b", "wz_b", "vx_world",
                                       "cmd_vx", "cmd_vy", "cmd_wz", "power", "power_pos",
                                       "tilt_deg", "roll_deg", "pitch_deg")}
    log.update(t=np.asarray(t, dtype=float), tau=np.zeros((k, n)), actions=np.zeros((k, n)),
               sat=np.zeros((k, n)), q=np.zeros((k, n)), mass=22.9, fell=fell, fell_at=fell_at,
               fall_reason="test" if fell else None, finish_t=None, stalled=False, obstacle_contact_ticks=0,
               self_contacts=0, self_fmax=0.0, self_clearance=1.0, self_pairs={},
               jrange=np.tile([-1.0, 1.0], (n, 1)), jlimited=np.ones(n, bool), infer_ms=0.1, policy_dt=0.02)
    return log


def test_fall_during_settle_does_not_crash_metrics():
    import numpy as np
    suite = {s.name: s for s in lb.build_suite(LIM, False, 0, False)}
    t = np.arange(-1.0, -0.5, 0.02)                             # fell before the run window opened
    for name in ("dash100", "terrain_curbs_v1", "yaw_speed_w0.5", "push_L_v0", "stand"):
        m = lb.metrics(suite[name], _fake_log(t, fell=True, fell_at=-0.6))
        assert m["fell"] and m["fell_during_settle"]
    m = lb.metrics(suite["dash100"], _fake_log(t, fell=True, fell_at=-0.6))
    assert np.isnan(m["top_speed_1s"]) and np.isnan(m["launch_max_pitch_deg"])
    assert "during the settle" in lb.gate_failure_reason(m)


def test_metrics_report_both_cots():
    import numpy as np
    sc = lb.Scenario("sweep_vx_1", "speed", cmd=(1.0, 0.0, 0.0), duration=8.0)
    t = np.arange(-1.0, 8.0, 0.02)
    log = _fake_log(t)
    log["x"] = np.clip(t, 0, None); log["vx_world"] = np.where(t >= 0, 1.0, 0.0); log["vx_b"] = log["vx_world"]
    log["power"][:] = 100.0; log["power_pos"][:] = 60.0
    m = lb.metrics(sc, log)
    assert m["cot_energy_pos"] == pytest.approx(0.6 * m["cot_energy"], rel=1e-6)
    assert m["progress_ratio"] == pytest.approx(log["x"].max() / 8.0)


def test_stage_policy_puts_deploy_next_to_pt_and_in_params(tmp_path):
    import argparse
    sub = tmp_path / "sub"; sub.mkdir()
    for f in ("final.pt", "deploy.yaml", "agent.yaml"):
        (sub / f).write_text(f)
    pt, tmp = lb.stage_policy(argparse.Namespace(policy=None, submission=str(sub)))
    from pathlib import Path
    d = Path(pt).parent
    assert (d / "deploy.yaml").read_text() == "deploy.yaml" == (d / "params" / "deploy.yaml").read_text()
    assert (d / "params" / "agent.yaml").exists()


def test_reports_are_utf8(tmp_path):
    res = [_r("dash100", "speed", True, top_speed_1s=3.0, finish_s=34.0, self_clearance_m=0.2, dnf=False)]
    S = lb.score(res, LIM, lb.DEFAULT_WEIGHTS)
    lb.write_reports(tmp_path, "t—label", LIM, S, res, {}, {"policy_params_text": "actor 0.3 M"})
    txt = (tmp_path / "scorecard.md").read_text(encoding="utf-8")
    assert "—" in txt and "t—label" in txt


def test_param_count_for_mlp_and_torchscript(tmp_path):
    torch = pytest.importorskip("torch")
    net = torch.nn.Sequential(torch.nn.Linear(360, 8), torch.nn.ELU(), torch.nn.Linear(8, 16))
    sd = {f"mlp.{k}": v for k, v in net.state_dict().items()}
    sd["distribution.std_param"] = torch.ones(16)
    torch.save({"actor_state_dict": sd, "critic_state_dict": sd,
                "estimator_state_dict": torch.nn.Linear(10, 3).state_dict()}, tmp_path / "m.pt")
    pc = lb.count_policy_params(str(tmp_path / "m.pt"))
    n = sum(p.numel() for p in net.parameters())
    assert pc["actor"] == n and pc["extra"] == {"estimator": 33}
    torch.jit.script(net).save(str(tmp_path / "j.pt"))
    assert lb.count_policy_params(str(tmp_path / "j.pt"))["actor"] == n

"""Phase16h checks (CPU, no simulation): config, p1_2159 reproduced, wheel cap, anchor mask, wheel ramp.

    python scripts/test_phase16h.py [path/to/p1_2159_c70]

1. The Phase16h env / runner configs build: 6-frame actor history, steep wheel terms off (member A's
   overspeed > 44 + touchdown rim match), gait reference, stand lock, stricter launch terms, speed cap
   6, backward lane 15 %, MirrorCapEstimatorModel (39.5 rad/s cap) + AnchorPPO (lr 1e-5, anchor
   1 -> 0.3 over 1500, actor frozen 50 updates), 3000 iterations saved every 100.
2. If p1_2159's folder is given (or found under ../team_models/baseline_b1): our model loaded from
   ``model_2159.pt`` reproduces ``model_2159_jit.pt`` exactly with the cap off, and our TorchScript
   export equals it on the legs with the wheels capped at 39.5 rad/s.
3. ``anchor_mask16h``: teacher trusted forward, not backward, not in 3.2-4.8 m/s.
4. ``wheel_ramp16h``: 0 below the ramp, positive above it, 0 outside the launch window.
5. ``gait_ref16h`` reads a driven 4.2 Hz stride back and pays member A's swing, not a small one.
6. ``stand_lock16h``: 0 in the stance, positive for a folded calf before the run, 0 once running.
Prints PASS as the last line.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def check_cfg() -> None:
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import phase3_stage
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16h_env_cfg import OFF_16H, dhav1w_phase16h_env_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16h_rl_cfg import dhav1w_phase16h_runner_cfg

    cfg = dhav1w_phase16h_env_cfg(stage=phase3_stage())
    R = cfg.rewards
    assert cfg.observations["actor"].history_length == 6
    for k in OFF_16H:
        assert k not in R or R[k].weight == 0.0, k
    assert "wheel_cat" not in R, "wheel CaT must be gone"
    assert R["wheel_overspeed"].params["limit"] == 44.0 and -0.01 < R["wheel_overspeed"].weight < 0
    assert R["touchdown_rim_match"].weight < 0 and R["gait_ref"].weight > 0
    assert R["stand_lock"].weight < 0 and R["stance_band"].weight <= -6.0 and R["launch_lock"].weight <= -4.0
    assert R["wheel_ramp"].weight <= -4.0
    tw = cfg.commands["twist"]
    vx = float(os.environ.get("XT16H_VX_MAX", 6.0))
    assert tw.rel_back_envs == float(os.environ.get("XT16H_BACK", 0.15)) and tw.honest_vx_max == vx
    sp = cfg.curriculum["speed_levels"].params
    assert sp["x_max_by_terrain"] == {"*": vx} and max(sp["ceiling_by_terrain"].values()) <= vx
    rl = dhav1w_phase16h_runner_cfg(stage=phase3_stage())
    assert rl.actor.class_name.endswith("MirrorCapEstimatorModel") and rl.actor.mirror and rl.actor.wheel_ff is None
    assert abs(rl.actor.wheel_cap * 5.0 - 39.5) < 1e-6
    assert rl.algorithm.class_name.endswith("AnchorPPO") and rl.algorithm.learning_rate == float(os.environ.get("XT16H_LR", 1e-5))
    assert rl.max_iterations == int(os.environ.get("XT16H_ITERS", 3000)) and rl.save_interval == int(os.environ.get("XT16H_SAVE_EVERY", 100))
    print(f"[16h] config ok: {len(R)} terms, steep wheel terms off (member A's overspeed > 44 + touchdown rim match), "
          f"gait reference, stand lock, speed cap {vx:g}, history 6, policy cap 39.5, lr {rl.algorithm.learning_rate:g}, "
          f"anchor {rl.algorithm.anchor_w0}->{rl.algorithm.anchor_w1} over {rl.algorithm.anchor_fade_updates}, "
          f"freeze {rl.algorithm.actor_freeze_updates}, {rl.max_iterations} iterations")


def check_gait_ref() -> None:
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    from xterra_loco.mjlab.tasks.velocity.mdp.phase16h import gait_ref16h, gait_reference16h

    dt, n = 0.02, 3
    v = torch.tensor([6.0, 6.0, 2.0])
    amp = torch.tensor([[0.28, 0.28, 0.18, 0.18, 0.30, 0.30, 0.37, 0.37],      # member A at 6 m/s (std x sqrt 2)
                        [0.07, 0.07, 0.05, 0.05, 0.05, 0.05, 0.07, 0.07],      # p16g-like small stride
                        [0.07, 0.07, 0.05, 0.05, 0.05, 0.05, 0.07, 0.07]])     # rolling speed: not asked
    data = SimpleNamespace(joint_pos=torch.zeros(n, 8))
    env = SimpleNamespace(step_dt=dt, episode_length_buf=torch.zeros(n, dtype=torch.long),
                          scene={"robot": SimpleNamespace(data=data)},
                          command_manager=SimpleNamespace(get_command=lambda name: torch.stack([v, 0 * v, 0 * v], 1)))
    cfg = SceneEntityCfg("robot", joint_ids=slice(None))
    for k in range(300):                                                       # 6 s of a 4.2 Hz stride
        t = k * dt
        data.joint_pos = amp * torch.sin(torch.tensor(2 * 3.14159265 * 4.2 * t))
        env.episode_length_buf = torch.full((n,), k + 2, dtype=torch.long)
        r = gait_ref16h(env, cfg)
    f = env._p16h_fr.mean(1)
    assert abs(float(f[0]) - 4.2) < 0.4, f
    assert float(r[0]) > 0.9 and float(r[1]) < 0.6 and float(r[2]) == 0.0, r
    ref = gait_reference16h(torch.tensor([4.0, 6.0]))
    print(f"[16h] gait reference ok: stride read {float(f[0]):.2f} Hz (4.2 driven); reward {[round(x, 2) for x in r.tolist()]} "
          f"(member A stride, small stride, 2 m/s); reference at 4 / 6 m/s: {[round(x, 2) for x in ref['f'].tolist()]} Hz, "
          f"rear calf {[round(x, 2) for x in ref['calf_r'].tolist()]} rad")


def check_stand() -> None:
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    from xterra_loco.mjlab.tasks.velocity.mdp.phase16h import stand_lock16h

    q0 = torch.zeros(3, 12)
    q = q0.clone()
    q[1, 2] = -0.35                                                             # a calf folded 0.35 rad before the run
    q[2, 2] = -0.35
    t = torch.tensor([1e3, 1e3, 0.5])                                           # env 2 is already running
    cmd = torch.zeros(3, 3)
    cmd[2, 0] = 5.0
    d = SimpleNamespace(joint_pos=q, default_joint_pos=q0, joint_vel=torch.zeros(3, 4),
                        root_link_lin_vel_b=torch.zeros(3, 3), root_link_ang_vel_b=torch.zeros(3, 3))
    term = SimpleNamespace(since_launch=lambda: t)
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda n: term, get_command=lambda n: cmd),
                          scene={"robot": SimpleNamespace(data=d)}, step_dt=0.02,
                          episode_length_buf=torch.full((3,), 50, dtype=torch.long))
    all_ = SceneEntityCfg("robot", joint_ids=slice(None))
    p = stand_lock16h(env, all_, all_)
    assert float(p[0]) == 0.0 and float(p[1]) > 5.0 and float(p[2]) == 0.0, p
    env.episode_length_buf = torch.full((3,), 10, dtype=torch.long)            # 0.2 s after reset: settling, free
    assert float(stand_lock16h(env, all_, all_).abs().sum()) == 0.0
    print(f"[16h] stand lock ok: {[round(x, 2) for x in p.tolist()]} (still stance, calf folded 0.35 rad before the run, running; settling after reset free)")


def _model(cap: float):
    from tensordict import TensorDict

    from xterra_loco.mjlab.rl.phase16h_model import MirrorCapEstimatorModel

    obs = TensorDict({"actor": torch.zeros(2, 360), "critic": torch.zeros(2, 414),
                      "estimator_target": torch.zeros(2, 3)}, batch_size=[2])
    return MirrorCapEstimatorModel(obs, {"actor": ["actor"]}, "actor", 16, hidden_dims=(512, 256, 128),
                                   activation="elu", estimator_hidden_dims=(256, 128), wheel_cap=cap,
                                   distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0,
                                                     "std_type": "scalar", "std_range": (1e-6, 0.4)})


def check_reproduce(folder: Path | None) -> None:
    if folder is None or not (folder / "model_2159.pt").is_file():
        print("[16h] p1_2159 not found: reproduction check skipped (pass its folder as the argument)")
        return
    ck = torch.load(folder / "model_2159.pt", map_location="cpu", weights_only=False)["actor_state_dict"]
    t = torch.jit.load(str(folder / "model_2159_jit.pt"), map_location="cpu")
    x = torch.randn(512, 360) * 0.4
    m = _model(100.0)
    m.load_state_dict(ck)
    with torch.no_grad():
        d = float((m.mean_from_actor_obs(x) - t(x)).abs().max())
    assert d < 1e-5, d
    mc = _model(39.5 / 5.0)
    mc.load_state_dict(ck)
    j = torch.jit.script(mc.as_jit())
    x = torch.cat([x, torch.randn(512, 360) * 2.0])     # wide inputs: the teacher's wheels pass 39.5 here
    with torch.no_grad():
        a, b = t(x), j(x)
    big = (a[:, 3::4].abs() * 5.0 > 40.0)
    if big.any():
        assert float(b[:, 3::4][big].abs().max()) * 5.0 <= 39.5 + 1e-4
    legs = [i for i in range(16) if i % 4 != 3]
    dl = float((a[:, legs] - b[:, legs]).abs().max())
    wmax = float(b[:, 3::4].abs().max()) * 5.0
    assert dl < 1e-5 and wmax <= 39.5 + 1e-4, (dl, wmax)
    print(f"[16h] p1_2159 reproduced: |ours - its jit| {d:.1e} (cap off); export legs {dl:.1e}, wheels <= {wmax:.2f} rad/s "
          f"(teacher up to {float(a[:, 3::4].abs().max()) * 5.0:.1f})")


def check_mask() -> None:
    from xterra_loco.mjlab.rl.phase16h_model import anchor_mask16h

    m = anchor_mask16h(torch.tensor([-1.0, 0.0, 2.0, 3.5, 4.0, 4.8, 5.5, 7.0]))
    assert m.tolist() == [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0], m
    print(f"[16h] anchor mask ok: {m.tolist()} at -1/0/2/3.5/4/4.8/5.5/7 m/s")


def check_ramp() -> None:
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    from xterra_loco.mjlab.tasks.velocity.mdp.phase16h import wheel_ramp16h

    t = torch.tensor([0.1, 0.1, 0.5, 2.0])
    w = torch.tensor([[3.0] * 4, [29.0] * 4, [30.0] * 4, [39.0] * 4])
    term = SimpleNamespace(since_launch=lambda: t)
    env = SimpleNamespace(num_envs=4, device="cpu", command_manager=SimpleNamespace(get_term=lambda n: term),
                          scene={"robot": SimpleNamespace(data=SimpleNamespace(joint_vel=w))})
    p = wheel_ramp16h(env, SceneEntityCfg("robot", joint_ids=slice(None)))
    assert float(p[0]) == 0.0 and float(p[1]) > 10.0 and float(p[2]) == 0.0 and float(p[3]) == 0.0, p
    print(f"[16h] wheel ramp ok: {[round(x, 2) for x in p.tolist()]} (p1-like 3 rad/s, p16g-like 29 at 0.1 s, on ramp, after)")


if __name__ == "__main__":
    arg = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else None
    if arg is None:
        for c in (REPO.parent / "team_models/baseline_b1/p1_2159_c70", REPO / "warm/p1_2159_c70"):
            if c.is_dir():
                arg = c
                break
    check_cfg()
    check_reproduce(arg)
    check_mask()
    check_ramp()
    check_gait_ref()
    check_stand()
    print("PASS")

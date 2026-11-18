"""Robust5 E / Y / EY / EYS configs (18 Nov), the ``yaw_rate_bias`` reward and
the payload lane's partial turning."""

from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_robust3_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_robust5_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_robust5e_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_robust5ey_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_robust5eys_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_robust5y_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_robust_env_cfg import (
    PAYLOAD, TURN,
)
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

_FNS = {
    "e": (dhav1w_highspeed_stride3_gait_sprint10_robust5e_env_cfg, True, False, False),
    "y": (dhav1w_highspeed_stride3_gait_sprint10_robust5y_env_cfg, False, True, False),
    "ey": (dhav1w_highspeed_stride3_gait_sprint10_robust5ey_env_cfg, True, True, False),
    "eys": (dhav1w_highspeed_stride3_gait_sprint10_robust5eys_env_cfg, True, True, True),
}


def _diff(a: dict, b: dict) -> set:
    return {k for k in set(a) | set(b) if k not in a or k not in b or repr(a[k]) != repr(b[k])}


def test_robust5_cfgs():
    base = dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg()
    for name, (fn, e, y, s) in _FNS.items():
        cfg = fn()
        gen = cfg.scene.terrain.terrain_generator
        props = {k: round(v.proportion, 4) for k, v in gen.sub_terrains.items()}
        assert abs(sum(props.values()) - 1.0) < 1e-6, (name, props)
        assert props["flat"] == (0.50 if e else 0.62), (name, props)
        assert cfg.commands["twist_target"].caps["curbs"] == ((5.0, 9.0) if e else (3.0, 9.0))
        tw = cfg.commands["twist"]
        assert ("yaw_rate_bias" in cfg.rewards) == y
        assert tuple(tw.turn_lanes) == ((TURN, PAYLOAD) if y else (TURN,))
        assert tw.turn_lane_prob == ({PAYLOAD: 0.4} if y else {})
        assert tuple(cfg.rewards["track_yaw_run"].params["_llanes"]) == ((TURN, PAYLOAD) if y else (TURN,))
        legs = {"leg_contact_rl", "leg_contact_rr", "leg_contact_fr"}
        assert (legs <= set(cfg.terminations)) == s and not (bool(legs & set(cfg.terminations)) and not s)
        names = {x.name for x in cfg.scene.sensors}
        assert (legs <= names) == s
        # Nothing else in the rewards / terminations differs from Robust3.
        extra_r = _diff({k: (v.weight, v.params) for k, v in cfg.rewards.items()},
                        {k: (v.weight, v.params) for k, v in base.rewards.items()})
        assert extra_r <= {"yaw_rate_bias", "track_yaw_run"}, (name, extra_r)
        extra_t = set(cfg.terminations) ^ set(base.terminations)
        assert extra_t <= {"leg_contact_rl", "leg_contact_rr", "leg_contact_fr"}, (name, extra_t)
        # Actor observations, actions and the network inputs are Robust3's.
        assert repr(cfg.observations["actor"]) == repr(base.observations["actor"])
        assert repr(cfg.actions) == repr(base.actions)
        fn(play=True)


class _Data(SimpleNamespace):
    pass


def _env(wz, cmd):
    data = _Data(root_link_ang_vel_b=torch.tensor([[0.0, 0.0, w] for w in wz]))
    cm = SimpleNamespace(get_command=lambda n: cmd)
    return SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, command_manager=cm,
                           step_dt=0.02, num_envs=len(wz), device="cpu")


def test_yaw_rate_bias():
    cmd = torch.tensor([[7.0, 0.0, 0.0], [7.0, 0.0, 0.0], [7.0, 0.0, 0.5], [0.0, 0.0, 0.0]])
    env = _env([0.2, 0.0, 0.2, 0.2], cmd)
    term = xr.yaw_rate_bias(SimpleNamespace(params={"tau_s": 0.5}), env)
    for _ in range(200):                     # 4 s: the EMA settles on the bias
        r = term(env, command_name="twist")
    assert abs(float(r[0]) - 0.2) < 1e-3     # straight, biased: charged linearly
    assert float(r[1]) == 0.0                # straight, no bias
    assert float(r[2]) == 0.0                # turning command: exempt
    assert float(r[3]) == 0.0                # standing: exempt
    # A stride-scale oscillation (+-0.3 rad/s at 3.25 Hz) averages out.
    term.reset()
    osc = []
    for i in range(200):
        w = 0.3 * torch.sin(torch.tensor(2 * 3.14159 * 3.25 * i * 0.02))
        env.scene["robot"].data.root_link_ang_vel_b[:, 2] = w
        osc.append(float(term(env, command_name="twist")[0]))
    assert max(osc[100:]) < 0.05, max(osc[100:])

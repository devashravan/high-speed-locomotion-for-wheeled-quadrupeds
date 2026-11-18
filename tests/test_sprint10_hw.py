"""HW / HWStrong / HWScratch configs (18 Nov) and the ``no_wheel_down`` reward."""

from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_hw_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_hw_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_hw_scratch_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_hw_strong_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_robust5_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_robust5eys_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr


def test_hw_cfgs():
    base = dhav1w_highspeed_stride3_gait_sprint10_robust5eys_env_cfg()
    for fn, w, start in ((dhav1w_highspeed_stride3_gait_sprint10_hw_env_cfg, -2.0, 6.5),
                         (dhav1w_highspeed_stride3_gait_sprint10_hw_strong_env_cfg, -4.0, 6.5),
                         (dhav1w_highspeed_stride3_gait_sprint10_hw_scratch_env_cfg, -2.0, 2.0)):
        cfg = fn()
        R = cfg.rewards
        assert R["no_wheel_down"].weight == w
        assert R["wheel_air_dwell"].params["speed_relax"] == 0.5
        assert R["diag_touchdown_sync_rate"].weight == 0.6
        assert R["motor_operating_region"].weight == -2.0
        assert tuple(cfg.events["motor_strength"].params["torque_range"]) == (0.85, 0.95)
        assert tuple(cfg.events["lane_motor"].params["torque_range_hard"]) == (0.80, 1.00)
        for t in ("self_contact", "leg_contact_rl", "leg_contact_rr", "leg_contact_fr"):
            assert cfg.terminations[t].params["force_threshold"] == 0.0
        e = cfg.curriculum["speed_envelope"].params
        assert (e["start_hi"], e["max_hi"]) == (start, 7.5)
        assert cfg.curriculum["speed_levels"].params["x_max"] == 7.5
        changed = {k for k in set(R) | set(base.rewards)
                   if k not in base.rewards or k not in R
                   or repr((R[k].weight, R[k].params)) != repr((base.rewards[k].weight, base.rewards[k].params))}
        assert changed == {"no_wheel_down", "wheel_air_dwell", "diag_touchdown_sync_rate", "motor_operating_region"}, changed
        assert repr(cfg.observations["actor"]) == repr(base.observations["actor"])
        assert repr(cfg.actions) == repr(base.actions)
        fn(play=True)


def test_no_wheel_down():
    con = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 0.03, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    sensor = SimpleNamespace(data=SimpleNamespace(current_contact_time=con))
    cmd = torch.tensor([[6.0, 0.0, 0.0], [6.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    env = SimpleNamespace(scene={"wheels_ground_contact": sensor},
                          command_manager=SimpleNamespace(get_command=lambda n: cmd))
    r = xr.no_wheel_down(env, sensor_name="wheels_ground_contact", command_name="twist")
    assert r.tolist() == [1.0, 0.0, 0.0]     # airborne & moving / one wheel down / standing

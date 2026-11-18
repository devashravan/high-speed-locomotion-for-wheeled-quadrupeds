"""SprintTrotStrideLegClearHwSafe: task diff vs LegClear and the
back-driven joint speed kernel (CPU).

    pytest tests/test_leg_clear_hw_safe.py -q
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import sprint_trot_stride_leg_clear_hw_safe_h12_env_cfg as hw
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

LEG_CLEAR = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearH12BlendXml-Dhav1w-Phase1"
HW_SAFE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearHwSafeH12BlendXml-Dhav1w-Phase1"
NEW = {"calf_over_no_load", "wheel_over_no_load"}


def test_hw_safe_task_changes_only_what_it_says():
    env, ref = load_env_cfg(HW_SAFE), load_env_cfg(LEG_CLEAR)
    for k in ("observations", "actions", "terminations", "curriculum", "commands", "events", "scene", "sim"):
        assert _norm(getattr(env, k)) == _norm(getattr(ref, k)), k
    assert (env.decimation, env.episode_length_s) == (ref.decimation, ref.episode_length_s)
    assert _norm(load_rl_cfg(HW_SAFE)) == _norm(load_rl_cfg(LEG_CLEAR))
    assert load_runner_cls(HW_SAFE) is load_runner_cls(LEG_CLEAR)

    assert set(env.rewards) == set(ref.rewards) | NEW
    for name in set(ref.rewards) - {"calf_limit_overrun"}:
        assert _norm(env.rewards[name]) == _norm(ref.rewards[name]), name
    c, cr = env.rewards["calf_limit_overrun"], ref.rewards["calf_limit_overrun"]
    assert (c.weight, cr.weight) == (hw.CALF_STOP_WEIGHT, -10.0)
    assert c.func is cr.func and _norm(c.params) == _norm(cr.params)

    for name, w, pat in (("calf_over_no_load", hw.CALF_NO_LOAD_WEIGHT, ".*_calf_joint"),
                         ("wheel_over_no_load", hw.WHEEL_NO_LOAD_WEIGHT, ".*_wheel_joint")):
        t = env.rewards[name]
        assert t.func is xr.joint_speed_over_no_load and t.weight == w < 0
        assert t.params["scale"] == hw.NO_LOAD_SCALE and t.params["asset_cfg"].joint_names == (pat,)

    # the parent config is not edited in place
    assert load_env_cfg(LEG_CLEAR).rewards["calf_limit_overrun"].weight == -10.0


def test_hw_safe_play_builds():
    play = load_env_cfg(HW_SAFE, play=True)
    assert NEW <= set(play.rewards) and play.rewards["calf_limit_overrun"].weight == hw.CALF_STOP_WEIGHT


def _env(dq, vnl):
    """Fake env: one actuator per joint with velocity_limit vnl[j]."""
    acts = [SimpleNamespace(target_ids=torch.tensor([j]), cfg=SimpleNamespace(velocity_limit=v))
            for j, v in enumerate(vnl)]
    robot = SimpleNamespace(actuators=acts, data=SimpleNamespace(joint_vel=torch.tensor(dq, dtype=torch.float32)))
    return SimpleNamespace(device="cpu", scene={"robot": robot})


def test_joint_speed_over_no_load_kernel():
    vnl = [9.52, 9.52, 45.0]
    env = _env([[9.0, -9.52, 44.0],          # at / below no-load: free, either sign
                [-10.472, 0.0, 0.0],         # calf 10 % past no-load: 1
                [0.0, 0.0, 49.5],            # wheel 10 % past: 1 (per joint's own v_nl)
                [10.472, -10.472, 54.0]],    # 1 + 1 + (0.2 / 0.1)^2 = 6
               vnl)
    cfg = SceneEntityCfg("robot")
    cfg.joint_ids = [0, 1, 2]
    out = xr.joint_speed_over_no_load(env, scale=0.1, asset_cfg=cfg)
    assert out.tolist() == pytest.approx([0.0, 1.0, 1.0, 6.0], abs=1e-4)

    # a second joint set gets its own v_nl cache entry
    cfg2 = SceneEntityCfg("robot")
    cfg2.joint_ids = [2]
    assert xr.joint_speed_over_no_load(env, scale=0.1, asset_cfg=cfg2).tolist() == pytest.approx([0, 0, 1.0, 4.0], abs=1e-4)
    assert xr.joint_speed_over_no_load(env, scale=0.1, asset_cfg=cfg).tolist() == pytest.approx([0, 1, 1, 6], abs=1e-4)

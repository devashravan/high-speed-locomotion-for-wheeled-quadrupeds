"""rl_ownfast r7t: the trainer chains r6's teachers over r5's (R6 -> R5 -> R3) and the r7 env writes both the lateral
cohort and the episode delay. Run with XT_D2_MIX_FLAT and XT_S_FRAC=0.4 set as in the launcher."""
from __future__ import annotations

import warnings

import pytest
import torch


def test_class_order():
    from xterra_loco.mjlab.rl.r3_bc import R3BCPPO
    from xterra_loco.mjlab.rl.r5_bc import R5BCPPO
    from xterra_loco.mjlab.rl.r6_bc import R6BCPPO
    from xterra_loco.mjlab.rl.r7_bc import R7BCPPO
    mro = R7BCPPO.__mro__
    assert mro.index(R6BCPPO) < mro.index(R5BCPPO) < mro.index(R3BCPPO)
    for name in ("_r1_weights", "update", "process_env_step"):
        assert getattr(R7BCPPO, name) is not getattr(R3BCPPO, name)


@pytest.fixture(scope="module")
def env():
    from mjlab.envs import ManagerBasedRlEnv
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r7_env_cfg as m
    cfg = m.r7_env_cfg(play=False)
    cfg.seed = 11
    cfg.scene.num_envs = 256
    cfg.events.pop("push_force", None)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = ManagerBasedRlEnv(cfg, device=device)
    e.reset()
    yield e
    e.close()


def test_env_has_lag_and_lateral(env):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_arm21s_env_cfg import B1_LAGS
    assert type(env.command_manager.get_term("twist")).__name__ == "R6Command"
    _, _, _, _, extras = env.step(torch.zeros(env.num_envs, 16, device=env.device))
    lag = extras["r5_lag"]
    assert lag.shape == (env.num_envs,)
    assert set(lag.long().unique().tolist()) <= set(B1_LAGS)

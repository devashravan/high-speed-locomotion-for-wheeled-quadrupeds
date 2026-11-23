"""CapRestore(Acs) resumed from model_36899 (cap 5.8, best 6.2): with
``reset_best_on_resume`` an at-cap error above the lowering bar lowers the cap;
without it the 0.2 m/s drop floor (6.2 - 0.2) lifts it to 6.0 instead, the
2026-11-24_00-27-32 caprestore_acs run."""

from dataclasses import asdict
from pathlib import Path

import pytest

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums

TASK = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockCapRestoreAcsH12BlendXml-Dhav1w-Phase1"
CKPT = Path(__file__).resolve().parents[1] / "runs" / "calf_cands" / "model_36899.pt"


@pytest.fixture(scope="module")
def runner(tmp_path_factory):
    if not CKPT.exists():
        pytest.skip(f"{CKPT} not available")
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = 8
    agent = load_rl_cfg(TASK)
    agent.logger = "tensorboard"
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent.clip_actions)
    r = load_runner_cls(TASK)(env, asdict(agent), str(tmp_path_factory.mktemp("log")), "cpu")
    yield r
    r.env.close()


def _exam(env, params, abs_err):
    """Run one exam on a full window with ``abs_err`` m/s of at-cap error."""
    p = dict(params)
    n = float(p["min_count"])
    env._xt_speed_win_err, env._xt_speed_win_mag, env._xt_speed_win_cnt = abs_err * n, 5.8 * n, n
    env._xt_speed_win_eps, env._xt_speed_win_falls = float(p["min_episodes"]), 0.0
    env.common_step_counter = int(env._xt_speed_last_change) + 10 * int(p.get("cooldown_steps", 480))
    import torch

    curriculums.speed_from_tracking(env, torch.arange(0), **p)
    return env._xt_speed_cap_x, env._xt_speed_best_cap_x


@pytest.mark.parametrize("reset", [True, False])
def test_restored_cap_can_fall(runner, reset):
    env = runner.env.unwrapped
    runner.load(str(CKPT))
    assert abs(env._xt_speed_cap_x - 5.8) < 1e-6 and abs(env._xt_speed_best_cap_x - 6.2) < 1e-6
    params = dict(env.curriculum_manager.get_term_cfg("speed_levels").params)
    assert params["reset_best_on_resume"] is True and params["max_drop_below_best"] == 0.2
    params["reset_best_on_resume"] = reset
    cap, best = _exam(env, params, abs_err=1.0)  # bar at cap 5.8: max(0.5, 0.14 * 5.8) = 0.81
    if reset:
        assert abs(cap - 5.7) < 1e-6 and abs(best - 5.8) < 1e-6
        cap, _ = _exam(env, params, abs_err=1.0)
        assert abs(cap - 5.6) < 1e-6  # floor 5.8 - 0.2
        cap, _ = _exam(env, params, abs_err=1.0)
        assert abs(cap - 5.6) < 1e-6
    else:
        assert abs(cap - 6.0) < 1e-6 and abs(best - 6.2) < 1e-6  # the bug: lifted to the floor


def test_fresh_run_unaffected(runner):
    """No restore: the flag changes nothing (best follows the cap)."""
    env = runner.env.unwrapped
    params = dict(env.curriculum_manager.get_term_cfg("speed_levels").params)
    env._xt_speed_cap_x = 5.0
    env._xt_speed_best_cap_x = 5.0
    env._xt_best_cap_written = 5.0
    cap, best = _exam(env, params, abs_err=0.1)  # under the raise bar: up
    assert abs(cap - 5.1) < 1e-6 and abs(best - 5.1) < 1e-6
    cap, best = _exam(env, params, abs_err=1.2)  # over the lowering bar: down, best kept
    assert abs(cap - 5.0) < 1e-6 and abs(best - 5.1) < 1e-6

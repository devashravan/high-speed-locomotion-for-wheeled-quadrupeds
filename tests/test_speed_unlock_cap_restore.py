"""SpeedUnlockCapRestore (+Acs): SpeedUnlock with model_36899's speed-cap bars.
Config deltas against SpeedUnlock / SpeedUnlockAcs / HwSafe, and resumes of
model_36899 and model_35900."""

from dataclasses import asdict
from pathlib import Path

import pytest

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

P = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClear"
HWSAFE = P + "HwSafeH12BlendXml-Dhav1w-Phase1"
SU = P + "FlyTrotRsiStableFastNoRefLat15SpeedUnlockH12BlendXml-Dhav1w-Phase1"
ACS = P + "FlyTrotRsiStableFastNoRefLat15SpeedUnlockAcsH12BlendXml-Dhav1w-Phase1"
CR = P + "FlyTrotRsiStableFastNoRefLat15SpeedUnlockCapRestoreH12BlendXml-Dhav1w-Phase1"
CRA = P + "FlyTrotRsiStableFastNoRefLat15SpeedUnlockCapRestoreAcsH12BlendXml-Dhav1w-Phase1"
CAP_KEYS = ("max_abs_err_up", "max_abs_err_up_frac", "max_abs_err_down", "max_abs_err_down_frac",
            "max_drop_below_best")
RUNS = Path(__file__).resolve().parents[1] / "runs"
CKPTS = {36899: RUNS / "hwsafe_cands" / "model_36899.pt", 35900: RUNS / "legclear_cands" / "model_35900.pt"}


def _same_except_cap(a, b):
    assert list(a.rewards) == list(b.rewards)
    for k, t in a.rewards.items():
        assert (t.weight, t.params) == (b.rewards[k].weight, b.rewards[k].params), k
    assert list(a.events) == list(b.events)
    assert a.scene.entities["robot"].articulation.actuators == b.scene.entities["robot"].articulation.actuators
    assert list(a.observations["actor"].terms) == list(b.observations["actor"].terms)
    assert list(a.observations["critic"].terms) == list(b.observations["critic"].terms)
    assert list(a.curriculum) == list(b.curriculum)
    for k in a.curriculum:
        pa, pb = dict(a.curriculum[k].params), dict(b.curriculum[k].params)
        if k == "speed_levels":
            for c in CAP_KEYS + ("reset_best_on_resume",):
                pa.pop(c, None), pb.pop(c, None)
        assert pa == pb, k


def test_cap_restore_takes_hwsafe_bars_only():
    hw, su, cr = load_env_cfg(HWSAFE), load_env_cfg(SU), load_env_cfg(CR)
    p_hw, p_cr = hw.curriculum["speed_levels"].params, cr.curriculum["speed_levels"].params
    assert {k: p_cr[k] for k in CAP_KEYS} == {k: p_hw[k] for k in CAP_KEYS}
    assert {k: p_cr[k] for k in CAP_KEYS} == {
        "max_abs_err_up": 0.35, "max_abs_err_up_frac": 0.1, "max_abs_err_down": 0.5,
        "max_abs_err_down_frac": 0.14, "max_drop_below_best": 0.2}
    assert p_cr["reset_best_on_resume"] is True  # 3d00868: 36899's best cap 6.2 would floor the cap at 6.0
    _same_except_cap(cr, su)
    assert asdict(cr.commands["twist"]) == asdict(su.commands["twist"])
    assert asdict(load_rl_cfg(CR)) == asdict(load_rl_cfg(SU))
    assert load_runner_cls(CR) is load_runner_cls(SU)


def test_cap_restore_acs_is_acs_on_restored_bars():
    acs, cr, cra = load_env_cfg(ACS), load_env_cfg(CR), load_env_cfg(CRA)
    _same_except_cap(cra, acs)
    assert asdict(cra.commands["twist"]) == asdict(acs.commands["twist"])
    p_cr, p_cra = cr.curriculum["speed_levels"].params, cra.curriculum["speed_levels"].params
    assert {k: p_cra[k] for k in CAP_KEYS} == {k: p_cr[k] for k in CAP_KEYS}
    assert cra.commands["twist"].sprint_acs_frac == 0.5
    assert asdict(load_rl_cfg(CRA)) == asdict(load_rl_cfg(ACS))


def test_play_cfgs_build():
    for t in (CR, CRA):
        assert load_env_cfg(t, play=True) is not None


@pytest.mark.parametrize("it", sorted(CKPTS))
def test_resumes(tmp_path, it):
    ckpt = CKPTS[it]
    if not ckpt.exists():
        pytest.skip(f"{ckpt.name} not in runs/")
    cfg = load_env_cfg(CRA)
    cfg.scene.num_envs = 4
    agent = load_rl_cfg(CRA)
    agent.num_steps_per_env, agent.logger = 4, "tensorboard"
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent.clip_actions)
    runner = load_runner_cls(CRA)(env, asdict(agent), str(tmp_path), "cpu")
    runner.load(str(ckpt))
    assert runner.current_learning_iteration == it
    runner.learn(num_learning_iterations=1)
    env.close()

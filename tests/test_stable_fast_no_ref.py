"""SprintTrotStrideLegClearFlyTrotRsiStableFastNoRef: RsiStableFast minus the two
TO imitation terms with RSI starts off; the network and RL cfg are the same, and
the lineage checkpoints (35900 LegClear ... 39300 Rsi) load strictly and train."""

from dataclasses import asdict
from pathlib import Path

import pytest

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import (
    sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_h12_env_cfg as nr,
)

P = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrot"
SF = P + "RsiStableFastH12BlendXml-Dhav1w-Phase1"
NOREF = P + "RsiStableFastNoRefH12BlendXml-Dhav1w-Phase1"
RUNS = Path(__file__).resolve().parents[1] / "runs"
CKPTS = [
    RUNS / "hwsafe_cands" / "model_36899.pt",
    RUNS / "legclear_cands" / "model_35900.pt",
    RUNS / "pitch_cands" / "model_38600.pt",
    RUNS / "rsi_cands" / "model_39300.pt",
]


def test_only_the_imitation_terms_and_rsi_starts_change():
    sf, new = load_env_cfg(SF), load_env_cfg(NOREF)
    assert set(nr.TO_IMITATION_TERMS) <= set(sf.rewards)
    assert list(new.rewards) == [k for k in sf.rewards if k not in nr.TO_IMITATION_TERMS]
    for k, term in new.rewards.items():
        assert term.weight == sf.rewards[k].weight, k
        assert term.params == sf.rewards[k].params, k
    for k in ("sprint_pitch", "calf_limit_overrun", "calf_over_no_load", "wheel_over_no_load",
              "roll_attitude", "accel_pitch"):
        assert k in new.rewards, k
    assert new.commands["rsi"].prob == 0.0 and sf.commands["rsi"].prob > 0.0
    rsi_new, rsi_sf = asdict(new.commands["rsi"]), asdict(sf.commands["rsi"])
    rsi_new.pop("prob"), rsi_sf.pop("prob")
    assert rsi_new == rsi_sf
    assert list(new.observations["actor"].terms) == list(sf.observations["actor"].terms)
    assert list(new.observations["critic"].terms) == list(sf.observations["critic"].terms)
    assert new.observations["actor"].history_length == sf.observations["actor"].history_length
    assert new.scene.entities["robot"].articulation.actuators == sf.scene.entities["robot"].articulation.actuators
    assert list(new.events) == list(sf.events) and list(new.curriculum) == list(sf.curriculum)


def test_same_network_and_rl_cfg():
    assert asdict(load_rl_cfg(NOREF)) == asdict(load_rl_cfg(SF))
    assert load_runner_cls(NOREF) is load_runner_cls(SF)


@pytest.mark.skipif(not all(p.exists() for p in CKPTS), reason="lineage checkpoints not in runs/")
def test_lineage_checkpoints_load_and_train(tmp_path):
    cfg = load_env_cfg(NOREF)
    cfg.scene.num_envs = 4
    agent = load_rl_cfg(NOREF)
    agent.num_steps_per_env, agent.logger = 4, "tensorboard"
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent.clip_actions)
    runner = load_runner_cls(NOREF)(env, asdict(agent), str(tmp_path), "cpu")
    for ckpt in reversed(CKPTS):  # 36899 last: the one that trains
        runner.load(str(ckpt))
        assert runner.current_learning_iteration == int(ckpt.stem.split("_")[1]), ckpt
    runner.learn(num_learning_iterations=1)
    env.close()

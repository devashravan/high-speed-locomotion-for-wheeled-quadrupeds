"""SprintTrotStrideLegClearFlyTrotRsiStableFastRefLight: only the two TO-reference
reward weights differ from RsiStableFast, the network and RL cfg are the same,
and an Rsi checkpoint resumes onto it."""

from dataclasses import asdict

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import (
    sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_ref_light_h12_env_cfg as rl,
)

P = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrot"
RSI = P + "RsiH12BlendXml-Dhav1w-Phase1"
SF = P + "RsiStableFastH12BlendXml-Dhav1w-Phase1"
LIGHT = P + "RsiStableFastRefLightH12BlendXml-Dhav1w-Phase1"
CHANGED = {"sprint_joint_ref": rl.JOINT_REF_WEIGHT, "sprint_stride_period_to": rl.STRIDE_PERIOD_WEIGHT}


def test_only_the_reference_weights_change():
    sf, new = load_env_cfg(SF), load_env_cfg(LIGHT)
    assert list(new.rewards) == list(sf.rewards)
    for k, term in new.rewards.items():
        if k in CHANGED:
            assert term.weight == CHANGED[k] and term.weight == sf.rewards[k].weight / 2
        else:
            assert term.weight == sf.rewards[k].weight, k
        assert term.params == sf.rewards[k].params, k
    assert list(new.observations["actor"].terms) == list(sf.observations["actor"].terms)
    assert new.observations["actor"].history_length == sf.observations["actor"].history_length
    assert new.scene.entities["robot"].articulation.actuators == sf.scene.entities["robot"].articulation.actuators
    assert list(new.events) == list(sf.events) and list(new.curriculum) == list(sf.curriculum)
    assert new.commands["rsi"] == sf.commands["rsi"]


def test_same_network_and_rl_cfg():
    assert asdict(load_rl_cfg(LIGHT)) == asdict(load_rl_cfg(SF))
    assert load_runner_cls(LIGHT) is load_runner_cls(SF)


def test_an_rsi_checkpoint_resumes_onto_ref_light(tmp_path):
    def runner(task, d):
        cfg = load_env_cfg(task)
        cfg.scene.num_envs = 4
        agent = load_rl_cfg(task)
        agent.num_steps_per_env, agent.logger = 4, "tensorboard"
        e = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent.clip_actions)
        return load_runner_cls(task)(e, asdict(agent), str(d), "cpu")

    r0 = runner(RSI, tmp_path / "rsi")
    r0.current_learning_iteration = 39300
    r0.save(str(tmp_path / "rsi" / "model_39300.pt"))
    r0.env.close()
    r1 = runner(LIGHT, tmp_path / "light")
    r1.load(str(tmp_path / "rsi" / "model_39300.pt"))
    assert r1.current_learning_iteration == 39300
    r1.learn(num_learning_iterations=1)
    r1.env.close()

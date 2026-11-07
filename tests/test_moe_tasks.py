"""Registered MoE study tasks (M0-M4): deploy contract and config parity.

Loads configs only (no simulator). Imports mjlab, so expect ~30 s of import.

    pytest tests/test_moe_tasks.py -q
"""

from __future__ import annotations

import dataclasses
import re

import pytest

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.moe_rl_cfg import (
    SPEED_OBS_INDEX,
    WHEEL_ACTION_IDS,
    Dhav1wMoeRunner,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.new_env_cfg import dhav1w_new_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import Dhav1wVelocityRunner

PHASE1 = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1"
TAGS = ("M0", "M0L", "M1", "M2", "M3", "M3b", "M4")
MOE = {  # tag -> (routing, aux_coef, num_experts)
    "M1": ("dense", 0.0, 2),
    "M2": ("sparse", 0.0, 2),
    "M3": ("sparse", 0.01, 2),
    "M3b": ("sparse_st", 0.01, 2),
    "M4": ("sparse_st", 0.01, 3),
}


def _task(tag: str) -> str:
    return f"xTerra-Mjlab-Velocity-HighSpeedMoe{tag}-Dhav1w-Phase1"


def _norm(cfg) -> str:
    """repr with object addresses stripped: each build makes new lambdas (spec_fn, ...)."""
    return re.sub(r" at 0x[0-9A-Fa-f]+", "", repr(cfg))


def _contract(group) -> tuple:
    """What the deployed actor depends on: term order, function, params, scale, clip, history."""
    terms = tuple((n, t.func, repr(t.params), t.scale, t.clip) for n, t in group.terms.items())
    return terms, group.history_length, group.concatenate_terms


def test_all_study_tasks_registered_with_the_right_runner():
    tasks = set(list_tasks())
    for tag in TAGS:
        assert _task(tag) in tasks
        expect = Dhav1wMoeRunner if tag in MOE else Dhav1wVelocityRunner
        assert load_runner_cls(_task(tag)) is expect


@pytest.mark.parametrize("tag", TAGS)
@pytest.mark.parametrize("play", [False, True])
def test_env_is_new_env_cfg_unchanged(tag, play):
    assert _norm(load_env_cfg(_task(tag), play=play)) == _norm(dhav1w_new_env_cfg(play=play))


@pytest.mark.parametrize("tag", TAGS)
def test_actor_obs_and_actions_match_the_deploy_contract(tag):
    env, ref = load_env_cfg(_task(tag)), load_env_cfg(PHASE1)
    assert _contract(env.observations["actor"]) == _contract(ref.observations["actor"])
    assert list(env.observations["actor"].terms)[0] == "command"
    assert env.observations["actor"].terms["command"].params["command_name"] == "twist"
    assert _norm(env.actions) == _norm(ref.actions)  # action terms, order, scales, clips
    # Actuators, PD gains, limits, model. new_env_cfg turns robot self-collisions
    # on (conaffinity 1, a contact filter, not a hardware value), so the
    # collision cfgs are left out of the comparison.
    robot, ref_robot = (dataclasses.replace(c.scene.entities["robot"], collisions=()) for c in (env, ref))
    assert _norm(robot) == _norm(ref_robot)
    assert env.sim.mujoco.timestep * env.decimation == pytest.approx(0.02)


@pytest.mark.parametrize("tag", TAGS)
def test_rl_parity_with_the_baseline(tag):
    m0, cfg = load_rl_cfg(_task("M0")), load_rl_cfg(_task(tag))
    assert cfg.experiment_name == "mjlab/dhav1w_moe_hybrid"
    assert cfg.clip_actions == 100.0
    assert dict(cfg.obs_groups) == {"actor": ("actor",), "critic": ("critic",)}
    for f in ("num_steps_per_env", "max_iterations", "save_interval", "seed"):
        assert getattr(cfg, f) == getattr(m0, f), f
    assert cfg.critic == m0.critic
    assert cfg.actor.distribution_cfg == m0.actor.distribution_cfg
    assert cfg.actor.activation == m0.actor.activation
    base_alg = {f.name: getattr(m0.algorithm, f.name) for f in dataclasses.fields(m0.algorithm)}
    for k, v in base_alg.items():
        if k != "class_name":
            assert getattr(cfg.algorithm, k) == v, k


def test_baselines():
    assert load_rl_cfg(_task("M0")).actor.hidden_dims == (512, 256, 128)
    assert load_rl_cfg(_task("M0L")).actor.hidden_dims == (768, 384, 192)
    assert load_rl_cfg(_task("M0")).actor.class_name == "MLPModel"


@pytest.mark.parametrize("tag", sorted(MOE))
def test_moe_actor_and_algorithm(tag):
    routing, aux, n = MOE[tag]
    cfg = load_rl_cfg(_task(tag))
    a, alg = cfg.actor, cfg.algorithm
    assert a.class_name == "xterra_loco.mjlab.rl.moe:MoeActor"
    assert alg.class_name == "xterra_loco.mjlab.rl.moe_ppo:MoePPO"
    assert (a.routing, alg.moe_aux_coef, a.num_experts, a.top_k) == (routing, aux, n, 1)
    assert a.hidden_dims == (512, 256, 128)  # each expert = the stock actor
    assert a.gate_hidden_dims == (128, 64)  # paper
    assert a.speed_obs_index == SPEED_OBS_INDEX
    assert alg.wheel_action_ids == WHEEL_ACTION_IDS


def test_speed_column_is_the_newest_commanded_vx():
    group = load_env_cfg(_task("M3")).observations["actor"]
    assert SPEED_OBS_INDEX == (group.history_length - 1) * 3


# ------------------------------------------------- velocity-estimator rows
EST_TAGS = ("M0Est", "M3Est", "M3bEst")


def test_estimator_tasks_registered_with_the_right_runner():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.velocity_estimator_rl_cfg import (
        Dhav1wVelocityEstimatorRunner,
    )

    assert load_runner_cls(_task("M0Est")) is Dhav1wVelocityEstimatorRunner
    assert load_runner_cls(_task("M3Est")) is Dhav1wMoeRunner
    assert load_runner_cls(_task("M3bEst")) is Dhav1wMoeRunner


@pytest.mark.parametrize("tag", EST_TAGS)
def test_estimator_env_is_new_env_plus_label_only(tag):
    env, base = load_env_cfg(_task(tag)), dhav1w_new_env_cfg()
    assert set(env.observations) == set(base.observations) | {"estimator_target"}
    tgt = env.observations["estimator_target"]
    assert list(tgt.terms) == ["base_lin_vel"] and tgt.terms["base_lin_vel"].params == {"sensor_name": "robot/imu_lin_vel"}
    env.observations.pop("estimator_target")
    assert _norm(env) == _norm(base)


@pytest.mark.parametrize("tag", EST_TAGS)
def test_estimator_rows_keep_the_deploy_contract_and_parity(tag):
    env, ref = load_env_cfg(_task(tag)), load_env_cfg(PHASE1)
    assert _contract(env.observations["actor"]) == _contract(ref.observations["actor"])
    cfg, m0 = load_rl_cfg(_task(tag)), load_rl_cfg(_task("M0"))
    assert dict(cfg.obs_groups) == {"actor": ("actor",), "critic": ("critic",)}  # label never an input group
    assert cfg.critic == m0.critic and cfg.clip_actions == 100.0
    assert cfg.experiment_name == "mjlab/dhav1w_moe_hybrid"
    assert cfg.actor.estimator_hidden_dims == (256, 128)
    assert cfg.actor.hidden_dims == (512, 256, 128)
    assert cfg.load_checkpoint == r"model_\d+\.pt"


@pytest.mark.parametrize("tag, routing", [("M3Est", "sparse"), ("M3bEst", "sparse_st")])
def test_moe_estimator_rows(tag, routing):
    a = load_rl_cfg(_task(tag)).actor
    assert a.class_name == "xterra_loco.mjlab.rl.moe:MoeActor"
    assert (a.routing, a.num_experts, a.top_k) == (routing, 2, 1)
    assert load_rl_cfg(_task(tag)).algorithm.moe_aux_coef == 0.01


# ------------------------------------------- robot-file wheel contact (Xml rows)
XML_TAGS = ("M0EstXml", "M3bEstXml")


def _compiled_geoms(robot_cfg) -> dict:
    """Edit the robot file's spec with the entity's collision cfgs, as mjlab does."""
    spec = robot_cfg.spec_fn()
    for c in robot_cfg.collisions:
        c.edit_spec(spec)
    return {g.name: (g.condim, tuple(g.friction), tuple(g.solimp), tuple(g.solref), g.priority,
                     g.contype, g.conaffinity) for g in spec.geoms if g.name.endswith("_collision")}


@pytest.mark.parametrize("tag", XML_TAGS)
def test_xml_rows_simulate_the_robot_files_wheel(tag):
    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import get_spec
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.xml_wheel_contact_env_cfg import WHEEL_GEOM_NAMES

    spec = get_spec()  # keep a reference: geoms of a freed spec read as garbage
    raw = {g.name: (g.condim, tuple(g.friction), tuple(g.solimp), tuple(g.solref)) for g in spec.geoms}
    for play in (False, True):
        got = _compiled_geoms(load_env_cfg(_task(tag), play=play).scene.entities["robot"])
        base = _compiled_geoms(load_env_cfg(_task(tag.removesuffix("Xml")), play=play).scene.entities["robot"])
        for name in WHEEL_GEOM_NAMES:
            assert got[name][:4] == raw[name], name
            assert got[name][0] == 6 and got[name][1] == (0.8, 0.02, 0.01) and got[name][2][2] == 0.001
            assert got[name][4:] == base[name][4:]  # priority, contype, conaffinity kept
            assert base[name][0] == 3  # the parent row really is condim 3
        assert {k: v for k, v in got.items() if k not in WHEEL_GEOM_NAMES} == \
               {k: v for k, v in base.items() if k not in WHEEL_GEOM_NAMES}


@pytest.mark.parametrize("tag", XML_TAGS)
def test_xml_rows_change_only_the_wheel_contact(tag):
    parent = _task(tag.removesuffix("Xml"))
    env, ref = load_env_cfg(_task(tag)), load_env_cfg(parent)
    strip = lambda c: dataclasses.replace(c.scene.entities["robot"], collisions=())  # noqa: E731
    assert _norm(strip(env)) == _norm(strip(ref))
    env.scene.entities["robot"] = ref.scene.entities["robot"]
    assert _norm(env) == _norm(ref)
    assert _norm(load_rl_cfg(_task(tag))) == _norm(load_rl_cfg(parent))
    assert load_runner_cls(_task(tag)) is load_runner_cls(parent)
    # Sliding friction stays randomised on axis 0 only: torsion/rolling keep the file's values.
    assert env.events["foot_friction"].params.get("axes") in (None, [0])


# ------------------------------------- M3bEstV2: stable LR + fall penalty
def test_m3best_v2_is_m3best_plus_lr_fix_entropy_and_fall_penalty():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.fall_penalty_env_cfg import FALL_PENALTY_WEIGHT

    v2, base = _task("M3bEstV2"), _task("M3bEst")
    assert load_runner_cls(v2) is Dhav1wMoeRunner
    for play in (False, True):
        env, ref = load_env_cfg(v2, play=play), load_env_cfg(base, play=play)
        fall = env.rewards.pop("fall_penalty")
        assert fall.func.__name__ == "is_terminated" and fall.weight == FALL_PENALTY_WEIGHT < 0
        assert _norm(env) == _norm(ref)
    cfg, ref = load_rl_cfg(v2), load_rl_cfg(base)
    assert cfg.algorithm.kl_on_kept_routes is True and cfg.algorithm.entropy_coef == 0.005
    assert ref.algorithm.kl_on_kept_routes is False and ref.algorithm.entropy_coef == 0.01
    cfg.algorithm.kl_on_kept_routes, cfg.algorithm.entropy_coef = False, 0.01
    assert _norm(cfg) == _norm(ref)  # same network, experiment name and resume pattern

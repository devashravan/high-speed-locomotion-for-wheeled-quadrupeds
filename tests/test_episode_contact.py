"""Exercise contact latching in mjlab's CPU trainer loop."""

import mujoco
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg

from xterra_loco.mjlab.sensor.episode_contact import EpisodeContactSensorCfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_deploy_env_cfg import (
    LATCHED,
    dhav1w_phase4_deploy_speed_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp.contact_terminations import (
    apply_contact_latch,
    apply_ground_contact_latch,
    latched_any_contact,
)


def _contact_scene(spec: mujoco.MjSpec) -> None:
    spec.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(1, 1, 1))
    for name, x in (("calf", -0.5), ("wheel", 0.5)):
        body = spec.worldbody.add_body(name=name, pos=(x, 0, 0.2))
        body.add_freejoint()
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(0.1, 0, 0))


@pytest.fixture(scope="module")
def env():
    cfg = ManagerBasedRlEnvCfg(
        decimation=4,
        scene=SceneCfg(
            num_envs=2,
            spec_fn=_contact_scene,
            sensors=tuple(
                ContactSensorCfg(
                    name=name,
                    primary=ContactMatch(mode="geom", pattern=name),
                    secondary=ContactMatch(mode="geom", pattern="ground"),
                    reduce="netforce",
                )
                for name in ("calf", "wheel")
            ),
        ),
        sim=SimulationCfg(mujoco=MujocoCfg(timestep=0.005, gravity=(0, 0, 0))),
        events={},
        auto_reset=False,
    )
    apply_contact_latch(cfg, ("calf",))
    result = ManagerBasedRlEnv(cfg, device="cpu")
    yield result
    result.close()


def test_one_substep_zero_force_contact_terminates(env, monkeypatch):
    env.reset()
    sensor = env.scene["calf"]
    # Start slightly penetrating and separating, so the solver applies zero
    # normal force. By the next substep the geom is clear of the ground.
    env.sim.data.qpos[0, 2] = 0.0999
    env.sim.data.qvel[0, 2] = 1.0
    samples = []
    update = sensor.update

    def trace(dt):
        update(dt)
        samples.append((dt, int(sensor.data.found[0, 0]), sensor.data.force[0, 0].tolist()))

    monkeypatch.setattr(sensor, "update", trace)
    _, _, terminated, _, _ = env.step(torch.empty((2, 0), device="cpu"))

    assert samples == [(0.005, found, [0.0, 0.0, 0.0]) for found in (1, 0, 0, 0)]
    assert sensor.touched.tolist() == [True, False]
    assert terminated.tolist() == [True, False]


def test_single_env_reset_clears_only_that_latch(env):
    env.reset()
    env.sim.data.qpos[:, 2] = 0.0999
    env.sim.data.qvel[:, 2] = 1.0
    env.step(torch.empty((2, 0), device="cpu"))
    sensor = env.scene["calf"]
    assert sensor.touched.tolist() == [True, True]

    env.reset(env_ids=torch.tensor([0]))
    assert sensor.touched.tolist() == [False, True]
    env.reset()
    assert sensor.touched.tolist() == [False, False]


def test_wheel_ground_contact_does_not_terminate(env):
    env.reset()
    env.sim.data.qpos[:, 9] = 0.0999
    _, _, terminated, _, _ = env.step(torch.empty((2, 0), device="cpu"))

    assert env.scene["wheel"].data.found[:, 0].tolist() == [1.0, 1.0]
    assert env.scene["calf"].touched.tolist() == [False, False]
    assert terminated.tolist() == [False, False]


def test_phase4_deploy_latches_every_forbidden_pair():
    """The team lead's Phase4-Deploy: legs vs trunk, all six leg pairs, legs and trunk on the ground are
    latched any-contact terminations; the wheels' ground sensor is untouched."""
    cfg = dhav1w_phase4_deploy_speed_env_cfg()
    sensors = {sensor.name: sensor for sensor in cfg.scene.sensors}
    for name in (*LATCHED, "leg_terrain_contact", "trunk_ground_touch"):
        assert isinstance(sensors[name], EpisodeContactSensorCfg), name
        key = "base_contact" if name == "trunk_ground_touch" else name
        assert cfg.terminations[key].func is latched_any_contact
        assert cfg.terminations[key].params == {"sensor_name": name}
    assert not isinstance(sensors["wheels_ground_contact"], EpisodeContactSensorCfg)
    assert "trunk_ground_touch" not in cfg.terminations
    pairs = {sensors[n].primary.pattern + (sensors[n].secondary.pattern,) for n in LATCHED[1:]}
    legs = ("FL_hip_link", "FR_hip_link", "RL_hip_link", "RR_hip_link")
    covered = {frozenset((a, b)) for t in pairs for a in t[:-1] for b in (t[-1],)}
    assert covered == {frozenset((a, b)) for i, a in enumerate(legs) for b in legs[i + 1:]}

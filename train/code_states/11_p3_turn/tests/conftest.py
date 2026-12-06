"""Shared test helpers: a minimal stand-in for ``ManagerBasedRlEnv`` and a clock-row builder.

The stub exposes only what the mdp terms under test read:
``num_envs``, ``device``, ``step_dt``, ``command_manager.get_command(name)``
and ``scene[sensor].data.force / .found``.
"""
from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import pytest
import torch


def make_clock(offsets, phase: float, duty: float, f: float = 3.0) -> torch.Tensor:
    """One ``[1, 10]`` gait-clock row: ``[sin, cos] x (FL, FR, RL, RR), duty, f/4``."""
    phi = (phase + torch.tensor(offsets, dtype=torch.float32)) % 1.0
    row = torch.zeros(1, 10)
    row[0, 0:8:2] = torch.sin(2 * math.pi * phi)
    row[0, 1:8:2] = torch.cos(2 * math.pi * phi)
    row[0, 8] = duty
    row[0, 9] = f / 4.0
    return row


class _CommandManager:
    def __init__(self, cmds: dict[str, torch.Tensor], terms: dict | None = None):
        self._cmds = cmds
        self._terms = terms or {}

    def get_command(self, name: str) -> torch.Tensor:
        return self._cmds[name]

    def get_term(self, name: str):
        return self._terms[name]


class _Scene:
    def __init__(self, sensors: dict[str, SimpleNamespace]):
        self._sensors = sensors

    def __getitem__(self, name: str):
        return self._sensors[name]


def stub_env(num_envs: int, twist_vx: float, contact_force: torch.Tensor | None = None,
             clock: torch.Tensor | None = None, heights: torch.Tensor | None = None,
             gravity: torch.Tensor | None = None, terms: dict | None = None) -> SimpleNamespace:
    """Build the stub. ``contact_force`` is ``[B, 4, 3]``; ``clock`` is ``[B, 10]`` or ``[1, 10]``;
    ``gravity`` is the projected gravity in body frame ``[B, 3]`` (``robot.data.projected_gravity_b``);
    ``heights`` is the ``foot_terrain_patch`` axle-above-terrain reading, ``[B, 4]`` or ``[B, 4, P]``;
    ``terms`` maps command names to term objects for ``command_manager.get_term``."""
    twist = torch.zeros(num_envs, 3)
    twist[:, 0] = twist_vx
    cmds = {"twist": twist}
    if clock is not None:
        cmds["gait_clock"] = clock.expand(num_envs, -1).clone() if clock.shape[0] == 1 else clock
    sensors = {}
    if contact_force is not None:
        force = contact_force.clone()
        data = SimpleNamespace(force=force, found=force.norm(dim=-1) > 1.0)
        sensors["wheels_ground_contact"] = SimpleNamespace(data=data)
    if heights is not None:
        sensors["foot_terrain_patch"] = SimpleNamespace(data=SimpleNamespace(heights=heights.clone()))
    if gravity is not None:
        sensors["robot"] = SimpleNamespace(data=SimpleNamespace(projected_gravity_b=gravity.clone()))
    return SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        step_dt=0.02,
        command_manager=_CommandManager(cmds, terms),
        scene=_Scene(sensors),
    )


@pytest.fixture(name="stub_env")
def stub_env_fixture():
    return stub_env


TG_ENV_NUM = 4


@pytest.fixture(scope="session")
def tg_env():
    """A real 4-env TG teacher env (sample clock), on cuda:0 when available.

    Small terrain (2 rows) to keep the build fast. Every twist command is a sprint command
    (3.5-6 m/s straight ahead), so the clock is on in every env from the first reset. Tests
    that change state put it back or only read it.
    """
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import (
        dhav1w_phase3_tg_teacher_env_cfg,
    )

    cfg = dhav1w_phase3_tg_teacher_env_cfg(play=False, clock_mode="sample")
    cfg.scene.num_envs = TG_ENV_NUM
    cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.curriculum.pop("sprint_lane")  # it would hold the lane off below the 3.0 m/s exam cap
    twist = cfg.commands["twist"]
    twist.rel_sprint_envs = 1.0
    twist.rel_standing_envs = 0.0
    twist.rel_heading_envs = 0.0
    for lane in ("rel_atcap_envs", "rel_lowspeed_envs", "rel_probe_envs", "rel_axis_only_envs"):
        if hasattr(twist, lane):
            setattr(twist, lane, 0.0)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        # mjlab's scene attach notes on the dhav1w MJCF (keyframes, <option>, attach policy).
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    yield env
    env.close()

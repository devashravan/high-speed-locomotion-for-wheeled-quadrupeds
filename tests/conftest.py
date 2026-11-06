"""Shared test helpers: a minimal stand-in for ``ManagerBasedRlEnv`` and a clock-row builder.

The stub exposes only what the mdp terms under test read:
``num_envs``, ``device``, ``step_dt``, ``command_manager.get_command(name)``
and ``scene[sensor].data.force / .found``.
"""
from __future__ import annotations

import math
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
    def __init__(self, cmds: dict[str, torch.Tensor]):
        self._cmds = cmds

    def get_command(self, name: str) -> torch.Tensor:
        return self._cmds[name]


class _Scene:
    def __init__(self, sensors: dict[str, SimpleNamespace]):
        self._sensors = sensors

    def __getitem__(self, name: str):
        return self._sensors[name]


def stub_env(num_envs: int, twist_vx: float, contact_force: torch.Tensor | None = None,
             clock: torch.Tensor | None = None, heights: torch.Tensor | None = None,
             gravity: torch.Tensor | None = None) -> SimpleNamespace:
    """Build the stub. ``contact_force`` is ``[B, 4, 3]``; ``clock`` is ``[B, 10]`` or ``[1, 10]``;
    ``gravity`` is the projected gravity in body frame ``[B, 3]`` (``robot.data.projected_gravity_b``);
    ``heights`` is the ``foot_terrain_patch`` axle-above-terrain reading, ``[B, 4]`` or ``[B, 4, P]``."""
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
        command_manager=_CommandManager(cmds),
        scene=_Scene(sensors),
    )


@pytest.fixture(name="stub_env")
def stub_env_fixture():
    return stub_env

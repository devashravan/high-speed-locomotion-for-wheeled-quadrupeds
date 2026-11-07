"""HOUND episode state continuation on the real env (CPU, MuJoCo Warp).

Builds the M3bEstV2Cont env with a few robots and a short episode, records
the true terminal state independently (by wrapping ``sim.reset``, which runs
right after the capture hook), and checks what the next episode starts from.

    pytest tests/test_episode_continuation.py -q        (~1-2 min: env build)
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.fall_penalty_env_cfg import (
    dhav1w_velocity_estimator_fall_penalty_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp.commands import EpisodeContinuationCommand

TASK = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2Cont-Dhav1w-Phase1"
N, STEPS = 8, 15  # episode_length_s = 0.3 s -> time-out after 15 policy steps


def _norm(cfg) -> str:
    import re

    return re.sub(r" at 0x[0-9A-Fa-f]+", "", repr(cfg))


def test_cfg_adds_only_the_continuation_terms():
    env, base = load_env_cfg(TASK), dhav1w_velocity_estimator_fall_penalty_env_cfg()
    assert list(env.commands)[-1] == "continuation" and list(env.commands).index("twist") == 0
    c = env.commands.pop("continuation")
    assert (c.continue_prob, c.max_cmd_change, c.ramp_time_s, c.terrain_names) == (0.25, 2.0, 1.0, ("flat",))
    assert env.curriculum.pop("episode_continuation").params == {"command_name": "continuation"}
    assert _norm(env) == _norm(base)
    play = load_env_cfg(TASK, play=True)
    assert "continuation" not in play.commands and "episode_continuation" not in play.curriculum


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = N
    cfg.episode_length_s = STEPS * 0.02
    cont = cfg.commands["continuation"]
    # Every ending eligible and continued, on any column: the test checks the
    # carry-over itself, not the eligibility filter (tested separately below).
    cfg.commands["continuation"] = dataclasses.replace(
        cont, continue_prob=1.0, terrain_names=tuple(cfg.scene.terrain.terrain_generator.sub_terrains),
        max_tilt_deg=90.0, max_axle_height_spread=10.0,
    )
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (-4.0, 4.0)  # wide, so the 2 m/s limit binds
    for name in [k for k, e in cfg.events.items() if e.mode == "interval"]:
        cfg.events.pop(name)  # no pushes between the record and the check
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    yield e
    e.close()


def _record(env):
    """Wrap sim.reset: snapshot the terminal state the moment before it is wiped."""
    robot = env.scene["robot"]
    rec = {}
    real = env.sim.reset

    def wrapped(env_ids=None):
        d = robot.data
        idx = d.indexing
        rec["root_q"] = d.data.qpos[:, idx.free_joint_q_adr].clone()
        rec["root_v"] = d.data.qvel[:, idx.free_joint_v_adr].clone()
        rec["joint_q"] = d.joint_pos.clone()
        rec["joint_v"] = d.joint_vel.clone()
        rec["actor_hist"] = {t: b.buffer.clone() for t, b in env.observation_manager._group_obs_term_history_buffer["actor"].items()}
        rec["action"] = env.action_manager.action.clone()
        rec["cmd"] = env.command_manager.get_term("twist").vel_command_b.clone()
        rec["ids"] = env_ids
        real(env_ids)

    env.sim.reset = wrapped
    return rec, lambda: setattr(env.sim, "reset", real)


def test_time_out_continues_with_the_exact_terminal_state(env):
    term: EpisodeContinuationCommand = env.command_manager.get_term("continuation")
    robot = env.scene["robot"]
    rec, undo = _record(env)
    g = torch.Generator().manual_seed(0)
    try:
        for _ in range(STEPS + 2):
            act = 0.3 * torch.randn(N, env.action_manager.total_action_dim, generator=g)
            env.step(act)
            if "ids" in rec:
                break
    finally:
        undo()
    assert "ids" in rec, "no reset happened"
    ids = rec["ids"]
    assert term.command[ids, 0].all(), "every time-out should have continued"
    d = robot.data
    idx = d.indexing
    # Joint state, orientation and every velocity unchanged.
    assert torch.equal(d.joint_pos[ids], rec["joint_q"][ids])
    assert torch.equal(d.joint_vel[ids], rec["joint_v"][ids])
    root_q = d.data.qpos[:, idx.free_joint_q_adr]
    assert torch.equal(root_q[ids, 3:7], rec["root_q"][ids, 3:7])
    assert torch.equal(d.data.qvel[:, idx.free_joint_v_adr][ids], rec["root_v"][ids])
    # Base moved to the env's tile origin.
    assert torch.allclose(root_q[ids, :2], env.scene.env_origins[ids, :2])
    # Obs history unbroken: the old frames shifted by one, the new frame appended.
    for t, old in rec["actor_hist"].items():
        new = env.observation_manager._group_obs_term_history_buffer["actor"][t].buffer
        assert torch.equal(new[ids, :-1], old[ids, 1:]), t
    # Last action carried (the actions obs term and action-rate penalties).
    assert torch.equal(env.action_manager.action[ids], rec["action"][ids])
    # Command within 2 m/s of the previous one on x and y, and within the range.
    cmd = env.command_manager.get_term("twist").vel_command_b
    assert ((cmd[ids, :2] - rec["cmd"][ids, :2]).abs() <= 2.0 + 1e-5).all()
    assert (cmd[ids, 0].abs() <= 4.0 + 1e-5).all()
    # No ramp on continuations.
    assert not term._ramp_active[ids].any()


def test_fresh_episode_ramps_the_command_from_zero(env):
    term: EpisodeContinuationCommand = env.command_manager.get_term("continuation")
    twist = env.command_manager.get_term("twist")
    env.reset()  # manual reset: no time-outs, so nothing continues
    assert not term.command[:, 0].any() and term._ramp_active.all()
    env.step(torch.zeros(N, env.action_manager.total_action_dim))
    moving = ~twist.is_standing_env & ~twist.is_world_env
    k = env.episode_length_buf[0].item()
    expect = term._ramp_target * (k * env.step_dt / term.cfg.ramp_time_s)
    assert torch.allclose(twist.vel_command_b[moving, :2], expect[moving], atol=1e-6)


def test_failed_or_tilted_endings_never_continue(env):
    term: EpisodeContinuationCommand = env.command_manager.get_term("continuation")
    ids = torch.arange(N)
    tm = env.termination_manager
    tm._truncated_buf[:] = True
    tm._terminated_buf[:] = True  # a failure on the same step
    assert term.capture(ids)["continue_frac"] == 0.0 and not term._pending.any()
    tm._terminated_buf[:] = False
    term.cfg.max_tilt_deg = 0.0  # nothing is perfectly upright
    try:
        assert term.capture(ids)["continue_frac"] == 0.0
    finally:
        term.cfg.max_tilt_deg = 90.0
        term._cos_tilt = 0.0
    term._pending[:] = False

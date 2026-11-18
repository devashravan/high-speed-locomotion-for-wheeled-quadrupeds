"""SprintTrotStrideLegClearToGait: task diff vs LegClearGait and the
flying-trot kernels with targets from the trajectory optimisation (CPU).

    pytest tests/test_leg_clear_to_gait.py -q
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import sprint_trot_stride_leg_clear_to_gait_h12_env_cfg as tg
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

GAIT = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearGaitH12BlendXml-Dhav1w-Phase1"
TO_GAIT = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearToGaitH12BlendXml-Dhav1w-Phase1"
NEW = {"sprint_stride_period_to", "sprint_flight_time_to", "sprint_stance_knee_to"}
REMOVED = {"sprint_stance_knee", "sprint_swing_fold", "stride_frequency_sprint"}
CHANGED = {"stride_frequency", "diagonal_swing"}
FEAS = Path(__file__).resolve().parents[1] / "analysis" / "feasibility"


def test_to_gait_task_changes_only_what_it_says():
    env, ref = load_env_cfg(TO_GAIT), load_env_cfg(GAIT)
    for k in ("observations", "actions", "terminations", "curriculum", "commands", "events"):
        assert _norm(getattr(env, k)) == _norm(getattr(ref, k)), k
    assert [s.name for s in env.scene.sensors] == [s.name for s in ref.scene.sensors]
    assert _norm(load_rl_cfg(TO_GAIT)) == _norm(load_rl_cfg(GAIT))
    assert load_runner_cls(TO_GAIT) is load_runner_cls(GAIT)

    assert set(env.rewards) == (set(ref.rewards) - REMOVED) | NEW
    for name in set(ref.rewards) - REMOVED - CHANGED:
        assert _norm(env.rewards[name]) == _norm(ref.rewards[name]), name

    # stride_frequency (pays SHORTER strides) is off on flat sprints, unchanged elsewhere
    sf, sr = env.rewards["stride_frequency"], ref.rewards["stride_frequency"]
    assert sf.func is xr.speed_terrain_relaxed and sf.weight == sr.weight
    assert sf.params["_inner"].endswith(".stride_frequency")
    assert (sf.params["_v0"], sf.params["_v1"], sf.params["_relax"], sf.params["_terrains"]) == (4.5, 5.5, 1.0, ("flat",))
    inner = {k: v for k, v in sf.params.items() if not k.startswith("_")}
    assert _norm(inner) == _norm(sr.params)

    # diagonal_swing: flight counts on flat sprints, the rest as before
    d, dr = dict(env.rewards["diagonal_swing"].params), dict(ref.rewards["diagonal_swing"].params)
    assert (d.pop("flight_terrains"), d.pop("flight_v0"), d.pop("flight_v1")) == (("flat",), 4.5, 5.5)
    assert d == dr and env.rewards["diagonal_swing"].weight == ref.rewards["diagonal_swing"].weight

    # the base config is not edited in place
    assert load_env_cfg(GAIT).rewards["stride_frequency"].func is xr.stride_frequency


def test_to_gait_play_builds():
    play = load_env_cfg(TO_GAIT, play=True)
    assert NEW <= set(play.rewards)


@pytest.mark.skipif(not FEAS.exists(), reason="analysis/feasibility not present")
def test_grids_are_the_feasibility_results():
    for k, kg in enumerate(tg.KG_GRID):
        for j, v in enumerate(tg.V_GRID):
            d = json.loads((FEAS / f"trot_v{v:g}_p{kg:g}_t1.json").read_text())
            assert d["ok"]
            assert tg.PERIOD_GRID[k][j] == pytest.approx(d["period"], abs=1e-3)
            assert tg.FLIGHT_GRID[k][j] == pytest.approx(d["T_flight"], abs=1e-3)
            assert tg.TO_CALF_FRONT_GRID[k][j] == pytest.approx(sum(d["stance_calf"]) / 2, abs=0.006)
            assert tg.TO_CALF_REAR_GRID[k][j] == pytest.approx(sum(d["stance_calf_rear"]) / 2, abs=0.006)


def test_calf_targets_capped_inside_the_straight_stop():
    for to, capped in ((tg.TO_CALF_FRONT_GRID, tg.CALF_FRONT_GRID), (tg.TO_CALF_REAR_GRID, tg.CALF_REAR_GRID)):
        for row_to, row in zip(to, capped):
            assert row == tuple(min(q, -1.2) for q in row_to)
    assert max(max(r) for r in tg.CALF_FRONT_GRID + tg.CALF_REAR_GRID) == -1.2
    p = load_env_cfg(TO_GAIT).rewards["sprint_stance_knee_to"].params
    assert p["front_grid"] == tg.CALF_FRONT_GRID and p["rear_grid"] == tg.CALF_REAR_GRID


# ------------------------------------------------------------------ kernels
class _Payload:
    def __init__(self, kg):
        self.payload_kg = torch.tensor(kg, dtype=torch.float)


def _env(cmd_vx, kg=None, flat=True, air=None, calf=None, force=None, ep_len=10, step=0):
    n = len(cmd_vx)
    gen = SimpleNamespace(curriculum=True, sub_terrains={"flat": None, "random_rough": None})
    terrain = SimpleNamespace(terrain_types=torch.full((n,), 0 if flat else 1))
    air = torch.zeros(n, 4) if air is None else torch.tensor(air, dtype=torch.float)
    fh = torch.zeros(n, 4, 1, 3) if force is None else torch.tensor(force, dtype=torch.float)[:, :, None, None] * torch.tensor([0.0, 0.0, 1.0])
    contact = SimpleNamespace(data=SimpleNamespace(current_air_time=air, force_history=fh))
    robot = SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros(n, 4) if calf is None else torch.tensor(calf, dtype=torch.float)))
    cm = SimpleNamespace(get_command=lambda name: torch.tensor([[v, 0.0, 0.0] for v in cmd_vx]))
    term = SimpleNamespace(func=_Payload(kg if kg is not None else [0.0] * n))
    em = SimpleNamespace(get_term_cfg=lambda name: term)

    class Scene(dict):
        pass

    scene = Scene(robot=robot, contact=contact)
    scene.terrain = terrain
    return SimpleNamespace(num_envs=n, device="cpu", scene=scene, command_manager=cm, event_manager=em,
                           step_dt=0.02, common_step_counter=step,
                           episode_length_buf=torch.full((n,), ep_len),
                           cfg=SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(terrain_generator=gen))))


GRID = dict(v_grid=(5.0, 6.0, 7.0), kg_grid=(0.0, 10.0))
G = ((1.0, 2.0, 4.0), (11.0, 12.0, 14.0))


def test_payload_kg_lookup_used():
    assert torch.equal(xdr.payload_kg(_env([6.0], kg=[3.0])), torch.tensor([3.0]))


def test_to_gait_target_bilinear_and_clamped():
    e = _env([5.0, 5.5, 6.5, 8.0, 4.0, 6.0, 6.0], kg=[0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 20.0])
    out = xr.to_gait_target(e, "twist", grid=G, **GRID)
    assert torch.allclose(out, torch.tensor([1.0, 1.5, 3.0, 4.0, 1.0, 7.0, 12.0]))
    with pytest.raises(ValueError):
        xr.to_gait_target(e, "twist", v_grid=(5.0, 6.0), kg_grid=(0.0, 10.0), grid=G)


def _stride(e, period, prev_stroke, td):
    n = e.num_envs
    out = {"touchdown": torch.tensor(td), "period": torch.tensor(period, dtype=torch.float),
           "prev_stroke": torch.tensor(prev_stroke, dtype=torch.float),
           "liftoff": torch.zeros(n, 4, dtype=torch.bool), "stroke": torch.zeros(n, 4)}
    e._xt_stride_cache = {"step": e.common_step_counter, "out": out}


def test_sprint_stride_period_to():
    kw = dict(sensor_name="contact", site_cfg=None, command_name="twist", ref_period=0.25, min_stroke=0.15,
              v_grid=(5.0, 7.0), kg_grid=(0.0, 15.0), period_grid=((0.55, 0.55), (0.45, 0.45)))
    # 0 kg target 0.55: period 0.40 is half way (0.5), 0.55 and longer pay 1, 0.20 pays 0;
    # a stride after a short stroke does not count
    e = _env([6.0, 6.0, 6.0, 6.0, 6.0])
    _stride(e, [[0.40, 0, 0, 0], [0.55, 0.7, 0, 0], [0.20, 0, 0, 0], [0.55, 0, 0, 0], [0.40, 0, 0, 0]],
            [[0.2, 0, 0, 0], [0.2, 0.2, 0, 0], [0.2, 0, 0, 0], [0.1, 0, 0, 0], [0.2, 0, 0, 0]],
            [[True, False, False, False], [True, True, False, False], [True, False, False, False],
             [True, False, False, False], [False, False, False, False]])
    assert torch.allclose(xr.sprint_stride_period_to(e, **kw) * e.step_dt, torch.tensor([0.5, 2.0, 0.0, 0.0, 0.0]))
    # 15 kg: target 0.45, so 0.40 pays 0.75
    e = _env([6.0], kg=[15.0])
    _stride(e, [[0.40, 0, 0, 0]], [[0.2, 0, 0, 0]], [[True, False, False, False]])
    assert torch.allclose(xr.sprint_stride_period_to(e, **kw) * e.step_dt, torch.tensor([0.75]))
    # gated: off the flat column, slow command
    for e in (_env([6.0], flat=False), _env([4.0])):
        _stride(e, [[0.55, 0, 0, 0]], [[0.2, 0, 0, 0]], [[True, False, False, False]])
        assert xr.sprint_stride_period_to(e, **kw).item() == 0.0
    # the pay RATE (gain x 4 / period) peaks at the target period
    tgt, ref = 0.55, 0.25
    rate = [min(max((p - ref) / (tgt - ref), 0), 1) / p for p in (0.3, 0.4, 0.5, 0.55, 0.6, 0.7)]
    assert max(rate) == rate[3]


def test_flight_state_and_flight_time():
    kw = dict(sensor_name="contact", command_name="twist", v_grid=(5.0, 7.0), kg_grid=(0.0, 15.0),
              flight_grid=((0.16, 0.16), (0.12, 0.12)))
    up, down = [[0.0] * 4], [[50.0, 0.0, 0.0, 0.0]]
    e = _env([6.0], force=down, step=0)
    pays = []
    seq = [down, up, up, up, up, down, down, up, up, up, up, up, up, up, up, up, up, down]
    for s, f in enumerate(seq):
        e.common_step_counter = s
        e.scene["contact"].data.force_history = torch.tensor(f)[:, :, None, None] * torch.tensor([0.0, 0.0, 1.0])
        pays.append(float(xr.sprint_flight_time_to(e, **kw)) * e.step_dt)
    # a 4-step flight (0.08 s) pays 0.5 at its touchdown; a 10-step one (0.20 s) is capped at 1
    assert pays[5] == pytest.approx(0.5) and pays[-1] == pytest.approx(1.0)
    assert sum(pays) == pytest.approx(1.5)
    # cached per step: a second call in the same step returns the same event
    assert float(xr.sprint_flight_time_to(e, **kw)) * e.step_dt == pytest.approx(1.0)
    # an episode restart drops a flight in progress
    e2 = _env([6.0], force=up, step=0)
    xr.sprint_flight_time_to(e2, **kw)
    e2.common_step_counter, e2.episode_length_buf = 1, torch.tensor([1])
    e2.scene["contact"].data.force_history = torch.tensor(down)[:, :, None, None] * torch.tensor([0.0, 0.0, 1.0])
    assert float(xr.sprint_flight_time_to(e2, **kw)) == 0.0
    # 15 kg target 0.12: 0.08 s pays 2/3; gated off the flat column
    e3 = _env([6.0], kg=[15.0], force=up)
    e3._xt_flight_run = torch.tensor([4.0])
    e3.scene["contact"].data.force_history = torch.tensor(down)[:, :, None, None] * torch.tensor([0.0, 0.0, 1.0])
    assert float(xr.sprint_flight_time_to(e3, **kw)) * e3.step_dt == pytest.approx(2 / 3)
    e4 = _env([6.0], flat=False, force=down)
    e4._xt_flight_run = torch.tensor([8.0])
    assert float(xr.sprint_flight_time_to(e4, **kw)) == 0.0


CFG = SimpleNamespace(name="robot", joint_ids=slice(None))


def test_sprint_stance_knee_to():
    kw = dict(sensor_name="contact", command_name="twist", v_grid=(5.0, 7.0), kg_grid=(0.0, 15.0),
              front_grid=((-1.2, -1.2), (-0.9, -0.9)), rear_grid=((-1.5, -1.5), (-1.1, -1.1)), std=0.4, asset_cfg=CFG)
    # front and rear at their own targets: 1; swapped: exp(-(0.3/0.4)^2)
    e = _env([6.0, 6.0], calf=[[-1.2, -1.2, -1.5, -1.5], [-1.5, -1.5, -1.2, -1.2]])
    k = torch.exp(torch.tensor(-(0.3 / 0.4) ** 2))
    assert torch.allclose(xr.sprint_stance_knee_to(e, **kw), torch.tensor([1.0, k]))
    # payload moves the targets: at 15 kg the 0 kg posture is off target
    e = _env([6.0], kg=[15.0], calf=[[-0.9, -0.9, -1.1, -1.1]])
    assert torch.allclose(xr.sprint_stance_knee_to(e, **kw), torch.tensor([1.0]))
    # swing legs are not scored; off the flat column nothing
    e = _env([6.0], air=[[0.1, 0.0, 0.1, 0.0]], calf=[[-3.0, -1.2, -3.0, -1.5]])
    assert torch.allclose(xr.sprint_stance_knee_to(e, **kw), torch.tensor([1.0]))
    assert xr.sprint_stance_knee_to(_env([6.0], flat=False, calf=[[-1.2] * 4]), **kw).item() == 0.0


def test_diagonal_swing_flight_option():
    up4, diag, rolling = [[0.1] * 4], [[0.1, 0.0, 0.0, 0.1]], [[0.0] * 4]
    kw = dict(sensor_name="contact", command_name="twist", v0=3.2, v1=4.2)
    # default: flight scores 0, a diagonal swing 1
    assert xr.diagonal_swing(_env([6.0], air=up4), **kw).item() == 0.0
    assert xr.diagonal_swing(_env([6.0], air=diag), **kw).item() == 1.0
    # with the option: flight scores like a swing on flat sprints only, rolling still 0
    fk = dict(kw, flight_terrains=("flat",), flight_v0=4.5, flight_v1=5.5)
    assert xr.diagonal_swing(_env([6.0], air=up4), **fk).item() == 1.0
    assert xr.diagonal_swing(_env([5.0], air=up4), **fk).item() == pytest.approx(0.5)
    assert xr.diagonal_swing(_env([6.0], air=up4, flat=False), **fk).item() == 0.0
    assert xr.diagonal_swing(_env([6.0], air=rolling), **fk).item() == 0.0
    assert xr.diagonal_swing(_env([6.0], air=diag), **fk).item() == 1.0

"""SprintTrotStrideLegClearFlyTrotRsiHipRefRowCaps (and the scratch line's HipRef):
the hip-abduction-feasible reference and per-row-band caps
(sprint_trot_stride_leg_clear_fly_trot_rsi_hip_ref_row_caps_h12_env_cfg.py,
sprint_trot_ref_scratch_hip_ref_row_caps_h30_phase_env_cfg.py, to_rsi_reference_hip.py)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_phase_head import _runner
from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import sprint_trot_stride_leg_clear_fly_trot_rsi_hip_ref_row_caps_h12_env_cfg as hr
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import to_rsi_reference_hip as ref
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import to_rsi_reference_wide as wide
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums

ROOT = Path(__file__).resolve().parents[1]
RSI_IMIT = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiImitH12BlendXml-Dhav1w-Phase1"
RSI_WIDE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiWideH12BlendXml-Dhav1w-Phase1"
HIP_REF = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiHipRefRowCapsH12BlendXml-Dhav1w-Phase1"
SCRATCH = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstSprintTrotRefScratchRowCapsSettleH30PhaseBlendXml-Dhav1w-Phase1"
SCRATCH_HIP = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstSprintTrotRefScratchHipRefRowCapsSettleH30PhaseBlendXml-Dhav1w-Phase1"
REF_REWARDS = (*hr.REF_TABLES, "sprint_pitch")


def _strip_reference(cfg):
    """The config with every field :func:`apply_to_reference` sets blanked."""
    rsi = cfg.commands["rsi"]
    rsi.reference_module, rsi.v_range, rsi.lag_v_max = None, None, None
    for name in REF_REWARDS:
        p = cfg.rewards[name].params
        for k in ("v_grid", "kg_grid", "period_grid", "joint_ref", "base_ref", "pitch_grid"):
            if k in p:
                p[k] = None
    return cfg


def test_reference_solutions_respect_the_hip_and_friction_limits():
    for kg in ref.KG_GRID:
        for v in ref.V_GRID:
            d = json.loads((ROOT / "runs" / "to_hipfric" / f"trot_v{v:g}_p{kg:g}_t1_cap.json").read_text())
            assert d["ok"] and d["args"]["mu"] == 0.6 and d["args"]["speed_frac"] == 1.0, (v, kg)
            assert d["peak_abd_torque"] <= d["args"]["abd_torque_max"] + 1e-3, (v, kg, d["peak_abd_torque"])
            assert d["args"]["abd_torque_max"] <= 40.0  # the abduction motor's effort limit


def test_reference_tables_have_the_wide_layout():
    K, V = len(ref.KG_GRID), len(ref.V_GRID)
    assert ref.N_PHASE == wide.N_PHASE
    assert torch.tensor(ref.PERIOD).shape == (K, V)
    assert torch.tensor(ref.BASE).shape == (K, V, 5, ref.N_PHASE)
    assert torch.tensor(ref.LEGS).shape == (K, V, 4, 5, ref.N_PHASE)
    assert torch.tensor(ref.JOINT_REF).shape == (K, V, 4, ref.N_PHASE)


def test_env_changes_only_the_reference_and_the_cap_curriculum():
    new, base = load_env_cfg(HIP_REF), load_env_cfg(RSI_WIDE)
    rsi = new.commands["rsi"]
    assert rsi.reference_module == ref.__name__
    assert ref.V_GRID[0] <= rsi.v_range[0] and rsi.v_range[1] <= ref.V_GRID[-1]
    R = new.rewards
    assert R["sprint_joint_ref"].params["joint_ref"] is ref.JOINT_REF
    assert R["sprint_trunk_ref"].params["base_ref"] is ref.BASE
    for name in hr.REF_TABLES:
        assert R[name].params["period_grid"] is ref.PERIOD and R[name].params["v_grid"] is ref.V_GRID
    pitch = R["sprint_pitch"].params["pitch_grid"]
    assert pitch == hr.mean_pitch_grid(ref) and len(pitch) == len(ref.KG_GRID)
    col = base.curriculum["terrain_speed_caps"]
    band = new.curriculum["terrain_band_speed_caps"]
    assert band.func is curriculums.terrain_band_speed_caps_from_tracking
    assert band.params == {**col.params, "row_edges": hr.ROW_EDGES}
    tw, btw = new.commands["twist"], base.commands["twist"]
    assert tw.terrain_cap_row_edges == hr.ROW_EDGES and tw.terrain_cap_overask_frac == 0.0
    assert "phase_target" not in new.observations
    # everything else is RsiWide's
    new.curriculum["terrain_speed_caps"] = new.curriculum.pop("terrain_band_speed_caps")
    new.curriculum["terrain_speed_caps"].func, new.curriculum["terrain_speed_caps"].params = col.func, col.params
    new.curriculum = {k: new.curriculum[k] for k in base.curriculum}
    tw.terrain_cap_row_edges, tw.terrain_band_speed_caps = btw.terrain_cap_row_edges, btw.terrain_band_speed_caps
    tw.terrain_speed_caps = btw.terrain_speed_caps
    assert _norm(_strip_reference(new)) == _norm(_strip_reference(base))


def test_play_cfg_is_rsi_wide_play_with_the_new_reference():
    new, base = load_env_cfg(HIP_REF, play=True), load_env_cfg(RSI_WIDE, play=True)
    assert new.commands["rsi"].prob == 0.0
    assert _norm(_strip_reference(new)) == _norm(_strip_reference(base))


def test_same_network_and_runner_as_rsi_imit():
    a, b = dataclasses.asdict(load_rl_cfg(HIP_REF)), dataclasses.asdict(load_rl_cfg(RSI_IMIT))
    assert _norm(a) == _norm(b)  # same experiment folder and network: --resume model_43200 works
    assert load_runner_cls(HIP_REF) is load_runner_cls(RSI_IMIT)


def test_scratch_hip_ref_changes_only_the_reference():
    new, base = load_env_cfg(SCRATCH_HIP), load_env_cfg(SCRATCH)
    assert new.commands["rsi"].reference_module == ref.__name__
    assert _norm(_strip_reference(new)) == _norm(_strip_reference(base))
    assert _norm(dataclasses.asdict(load_rl_cfg(SCRATCH_HIP))) == _norm(dataclasses.asdict(load_rl_cfg(SCRATCH)))
    assert load_runner_cls(SCRATCH_HIP) is load_runner_cls(SCRATCH)


def test_an_rsi_imit_checkpoint_resumes_onto_hip_ref(tmp_path):
    rb = _runner(RSI_IMIT, tmp_path / "imit")
    rb.current_learning_iteration = 43200
    uenv = rb.env.unwrapped
    uenv._xt_speed_tcap["blocks"]["cap"] = 2.75  # as model_43200 left it
    path = tmp_path / "imit" / "model_43200.pt"
    rb.save(str(path))
    obs = rb.env.get_observations()
    with torch.no_grad():
        a0 = rb.alg.get_policy().as_jit()(obs["actor"])
    rb.env.close()

    rs = _runner(HIP_REF, tmp_path / "hip")
    rs.load(str(path))  # a --resume
    with torch.no_grad():
        assert torch.allclose(rs.alg.get_policy().as_jit()(obs["actor"]), a0, atol=1e-5)
    env = rs.env.unwrapped
    env.episode_length_buf[:] = env.max_episode_length
    rs.learn(num_learning_iterations=1)
    assert [st["cap"] for st in env._xt_speed_tcap_band["blocks"]] == pytest.approx([2.75] * 4)
    rs.env.close()

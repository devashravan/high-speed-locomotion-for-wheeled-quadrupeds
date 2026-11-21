"""SprintTrotRefScratchRowCapsSettleH30Phase: RefScratchExploreCapped with per-row-band
speed caps and lower action-noise caps
(sprint_trot_ref_scratch_row_caps_h30_phase_env_cfg.py, moe_ref_scratch_settle_h30_phase_rl_cfg.py)."""

from __future__ import annotations

import dataclasses

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_phase_head import _runner
from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import moe_ref_scratch_settle_h30_phase_rl_cfg as srl
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import sprint_trot_ref_scratch_row_caps_h30_phase_env_cfg as rc
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import (
    sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg as rowcaps,
)
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums

CAPPED = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstSprintTrotRefScratchExploreCappedH30PhaseBlendXml-Dhav1w-Phase1"
SETTLE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstSprintTrotRefScratchRowCapsSettleH30PhaseBlendXml-Dhav1w-Phase1"
ROWCAPS = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiWideRowCapsH12PhaseBlendXml-Dhav1w-Phase1"


def test_env_changes_only_the_cap_curriculum_and_the_command_bands():
    new, base = load_env_cfg(SETTLE), load_env_cfg(CAPPED)
    col = base.curriculum["terrain_speed_caps"]
    band = new.curriculum["terrain_band_speed_caps"]
    assert "terrain_speed_caps" not in new.curriculum
    assert band.func is curriculums.terrain_band_speed_caps_from_tracking
    assert band.params == {**col.params, "row_edges": rc.ROW_EDGES}
    tw, btw = new.commands["twist"], base.commands["twist"]
    assert tw.terrain_cap_row_edges == rc.ROW_EDGES
    assert tw.terrain_band_speed_caps == {n: (s,) * 4 for n, (s, _c) in col.params["caps"].items()}
    assert tw.terrain_speed_caps == {} and tw.terrain_cap_overask_frac == 0.0
    # everything else is RefScratchExploreCapped's
    new.curriculum["terrain_speed_caps"] = new.curriculum.pop("terrain_band_speed_caps")
    new.curriculum["terrain_speed_caps"].func, new.curriculum["terrain_speed_caps"].params = col.func, col.params
    tw.terrain_cap_row_edges, tw.terrain_band_speed_caps = btw.terrain_cap_row_edges, btw.terrain_band_speed_caps
    tw.terrain_speed_caps = btw.terrain_speed_caps
    assert list(new.curriculum) == [*[k for k in base.curriculum if k != "terrain_speed_caps"], "terrain_speed_caps"]
    new.curriculum = {k: new.curriculum[k] for k in base.curriculum}
    assert _norm(new) == _norm(base)


def test_play_cfg_is_capped_play():
    assert _norm(load_env_cfg(SETTLE, play=True)) == _norm(load_env_cfg(CAPPED, play=True))


def test_rl_changes_only_the_noise_caps_and_entropy():
    rl, prl = load_rl_cfg(SETTLE), load_rl_cfg(CAPPED)
    assert (rl.algorithm.wheel_std_max, rl.algorithm.leg_std_max) == (srl.WHEEL_STD_MAX, srl.LEG_STD_MAX)
    assert rl.algorithm.entropy_coef == srl.ENTROPY_COEF and rl.algorithm.project_std
    a, b = dataclasses.asdict(rl), dataclasses.asdict(prl)
    for d in (a, b):
        for k in ("entropy_coef", "wheel_std_max", "leg_std_max"):
            d["algorithm"].pop(k)
    assert _norm(a) == _norm(b)  # same experiment, network and everything else: --resume works
    assert load_runner_cls(SETTLE) is load_runner_cls(CAPPED)


def test_rowcaps_is_unchanged_by_the_helper():
    cfg = load_env_cfg(ROWCAPS)
    assert cfg.commands["twist"].terrain_cap_row_edges == rowcaps.ROW_EDGES
    assert cfg.commands["twist"].terrain_cap_overask_frac == rowcaps.OVERASK_FRAC
    assert cfg.curriculum["terrain_band_speed_caps"].params["row_edges"] == rowcaps.ROW_EDGES
    assert rowcaps.apply_row_band_caps(load_env_cfg(ROWCAPS, play=True), rowcaps.ROW_EDGES) is False


def test_a_capped_checkpoint_resumes_onto_settle(tmp_path):
    rb = _runner(CAPPED, tmp_path / "capped")
    rb.current_learning_iteration = 6400
    uenv = rb.env.unwrapped
    uenv._xt_speed_tcap["blocks"]["cap"] = 2.0  # as model_6400 left it
    uenv._xt_speed_tcap["uneven"]["cap"] = 4.25
    std = rb.alg.get_policy().distribution.std_param
    with torch.no_grad():  # at the old caps, as in the run
        std.fill_(0.5)
        std[list(rb.alg.wheel_action_ids)] = 1.0
    path = tmp_path / "capped" / "model_6400.pt"
    rb.save(str(path))
    obs = rb.env.get_observations()
    with torch.no_grad():
        a0 = rb.alg.get_policy().as_jit()(obs["actor"])
    rb.env.close()

    rs = _runner(SETTLE, tmp_path / "settle")
    rs.load(str(path))  # a --resume
    assert rs.current_learning_iteration == 6400
    with torch.no_grad():
        assert torch.allclose(rs.alg.get_policy().as_jit()(obs["actor"]), a0, atol=1e-5)
    env = rs.env.unwrapped
    env.episode_length_buf[:] = env.max_episode_length  # end every episode: the bands seed at the next reset
    rs.learn(num_learning_iterations=1)
    assert not hasattr(env, "_xt_speed_tcap")
    assert [st["cap"] for st in env._xt_speed_tcap_band["blocks"]] == pytest.approx([2.0] * 4)
    assert [st["cap"] for st in env._xt_speed_tcap_band["uneven"]] == pytest.approx([4.25] * 4)
    std = rs.alg.get_policy().distribution.std_param.detach()
    wheels = list(rs.alg.wheel_action_ids)
    legs = [i for i in range(std.numel()) if i not in wheels]
    assert float(std[wheels].max()) <= srl.WHEEL_STD_MAX + 1e-6  # projected into the new caps
    assert float(std[legs].max()) <= srl.LEG_STD_MAX + 1e-6
    rs.env.close()

"""scripts/term_probe.py: telling a drive-off-the-world ending from a fall on the terrain."""
import importlib.util
from pathlib import Path

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_track_env_cfg import (
    dhav1w_phase4_track_env_cfg,
)

_SPEC = importlib.util.spec_from_file_location(
    "term_probe", Path(__file__).resolve().parents[1] / "scripts" / "term_probe.py")
tp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tp)


def test_world_half_extent_is_grid_plus_apron_with_one_column_per_sub_terrain():
    gen = dhav1w_phase4_track_env_cfg(stage=5).scene.terrain.terrain_generator
    # 20 rows x 24 m and 5 sub-terrains x 24 m (num_cols=10 is inert), 50 m apron each side.
    assert tp.world_half_extent(gen) == (290.0, 110.0)


def test_off_world_flags_roots_within_the_margin_of_the_apron_edge():
    pos = torch.tensor([[0.0, 0.0], [289.5, 0.0], [0.0, -109.2], [100.0, 60.0], [-291.0, 5.0],
                        [287.0, 107.0]])
    assert tp.off_world(pos, (290.0, 110.0), margin=1.5).tolist() == [
        False, True, True, False, True, False]


def test_command_tracker_reports_time_since_the_last_forward_command_change():
    tr = tp.CommandTracker(num_envs=2)
    # step 0: both start an episode (standing start, previous command 0)
    since, prev = tr.update(torch.tensor([5.0, 1.0]), torch.tensor([0, 0]))
    assert since.tolist() == [0, 0] and prev.tolist() == [0.0, 0.0]
    # env 0 holds its command, env 1 is resampled at step 30
    since, prev = tr.update(torch.tensor([5.0, 4.0]), torch.tensor([30, 30]))
    assert since.tolist() == [30, 0] and prev.tolist() == [0.0, 1.0]
    since, prev = tr.update(torch.tensor([5.05, 4.0]), torch.tensor([50, 50]))   # 0.05: no change
    assert since.tolist() == [50, 20] and prev.tolist() == [0.0, 1.0]
    # env 0 is reset (age 0): a new standing start even though the command is the same
    since, prev = tr.update(torch.tensor([5.05, 4.0]), torch.tensor([0, 51]))
    assert since.tolist() == [0, 21] and prev.tolist() == [0.0, 1.0]


def test_closest_pair_names_the_two_nearest_axles():
    axles = torch.tensor([[[0.27, 0.2, 0.0], [0.27, -0.2, 0.0], [-0.27, 0.2, 0.0], [-0.27, -0.2, 0.0]],
                          [[0.27, 0.2, 0.0], [0.27, -0.2, 0.0], [0.07, 0.2, 0.0], [-0.27, -0.2, 0.0]]])
    idx, dist = tp.closest_pair(axles)
    names = tp.pair_names(("FL", "FR", "RL", "RR"))
    assert names == ["FL-FR", "FL-RL", "FL-RR", "FR-RL", "FR-RR", "RL-RR"]
    assert names[idx[0]] in ("FL-FR", "RL-RR") and abs(float(dist[0]) - 0.4) < 1e-6
    assert names[idx[1]] == "FL-RL" and abs(float(dist[1]) - 0.2) < 1e-6


def test_tilt_direction_reads_the_body_frame_gravity():
    g = torch.tensor([[0.9, 0.1, -0.4],     # gravity along +x of the body: nose down
                      [-0.9, 0.1, -0.4],    # nose up
                      [0.2, -0.9, -0.4]])   # on its side
    assert [tp.TILTS[i] for i in tp.tilt_direction(g).tolist()] == ["nose down", "nose up", "rolled"]

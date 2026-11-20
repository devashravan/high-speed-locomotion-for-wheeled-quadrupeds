"""dhav1w estimator-probe envs: can an estimator head on the actor's inputs
recover the payload, the wheel contacts, the wheel heights and the ground
under the robot? Measured BEFORE any training run (repo ``docs/research_workflow.md``:
question first; plan in the chat of 20 Nov: payload head, 50-frame history).

Not a training task. ``scripts/mjlab/estimator_probe_record.py`` drives an
existing policy (its ``_jit.pt``) in this env and records, every few steps, a
50-frame actor history and the true values; ``scripts/mjlab/estimator_probe_fit.py``
fits small regressors on those recordings and scores them on held-out rollouts.

Built on the DONOR task's play env (its actor group, actuators, terminations;
play strips the training curricula and DR lanes), with:

- ``probe_history`` group: the actor group's terms, noise and scales, with a
  50-frame history (term-major, like the actor). Read by no network.
- ``probe_labels`` group (noise-free, 18 values): true body velocity (3; the
  positive control: the velocity estimator already works), payload mass and
  whole-robot COM shift (4), wheel contact (4), wheel rim height above the
  ground (4), ground plane slope forward / left and roughness (3).
- payload on every reset: ``payload_whole_body_com``, 0-10 kg (judge item 9),
  whole-robot COM shift +-7 cm x / y, 0..+14 cm z (judge, 14 Nov: the whole
  robot's), 15 % without payload, 30 % at a corner of the box.
- the donor's training wheel friction (startup), when it has one.
- terrain: Robust3's training terrain for both donors (flat, rough, obstacles,
  curbs, inverted curbs: the problem statement's flat + uneven + ~10 cm), every
  env on a random difficulty row (no terrain curriculum in play).
- commands: forward 0 .. ``vmax`` (the donor's deploy limit), half of the envs
  straight (vy = wz = 0), the rest with vy +-0.3 and wz +-0.5; 5 % standing;
  resampled every 3-6 s.
- episodes of 20 s, so each env sees several payloads.

The actor group itself is unchanged apart from noise being ON (as in
training), so the donor's ``_jit.pt`` reads exactly its training inputs.
"""

import copy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp as vel_mdp

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import DHAV1W_WHEEL_RADIUS
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xobs

from .highspeed_stride3_gait_sprint10_robust3_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg,
)
from .highspeed_stride3_gait_sprint8_env_cfg import dhav1w_highspeed_stride3_gait_sprint8_hist12_env_cfg

PROBE_HISTORY_LEN = 50
PROBE_EPISODE_S = 20.0
PAYLOAD_KG = (0.0, 10.0)
COM_SHIFT = {"shift_x": (-0.07, 0.07), "shift_y": (-0.07, 0.07), "shift_z": (0.0, 0.14)}
PAYLOAD_ZERO_FRAC, PAYLOAD_CORNER_FRAC = 0.15, 0.3

# Label layout of the ``probe_labels`` group (the record / fit scripts read it).
PROBE_LABELS = (
    ("vel", ("vx", "vy", "vz")),
    ("payload", ("mass_kg", "com_x", "com_y", "com_z")),
    ("contact", ("contact_FL", "contact_FR", "contact_RL", "contact_RR")),
    ("clearance", ("clear_FL", "clear_FR", "clear_RL", "clear_RR")),
    ("plane", ("slope_x", "slope_y", "roughness")),
)

ROBUST3_VMAX = 7.5    # Robust3 model_1000 deploy limit (doc section 59.10)
SPRINT8_B_VMAX = 6.5  # sprint8 B model_1200: top of its 6.6 m/s envelope (doc section 31)


def _probe_labels_group() -> ObservationGroupCfg:
    return ObservationGroupCfg(
        terms={
            "vel": ObservationTermCfg(
                func=envs_mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}
            ),
            "payload": ObservationTermCfg(func=xobs.payload_label),
            "contact": ObservationTermCfg(
                func=vel_mdp.foot_contact, params={"sensor_name": "wheels_ground_contact"}
            ),
            "clearance": ObservationTermCfg(
                func=xobs.wheel_clearance_label,
                params={"sensor_name": "foot_terrain_patch", "wheel_radius": DHAV1W_WHEEL_RADIUS},
            ),
            "plane": ObservationTermCfg(
                func=xobs.terrain_plane_label,
                params={"sensor_name": "terrain_scan", "asset_cfg": SceneEntityCfg("robot")},
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )


def estimator_probe_env_cfg(parent_fn, vmax: float) -> ManagerBasedRlEnvCfg:
    """The probe env on top of ``parent_fn``'s play env (see module docstring)."""
    cfg = parent_fn(play=True)
    train = parent_fn(play=False)

    # Observations: actor noise on (as in training); 50-frame copy; labels.
    cfg.observations["actor"].enable_corruption = True
    hist = copy.deepcopy(cfg.observations["actor"])
    hist.history_length = PROBE_HISTORY_LEN
    cfg.observations["probe_history"] = hist
    cfg.observations["probe_labels"] = _probe_labels_group()

    # Payload on every reset; no other trunk-mass event.
    for name in [k for k, e in cfg.events.items() if e.func in (xdr.lane_payload, xdr.pseudo_inertia_with_zero_frac)]:
        del cfg.events[name]
    cfg.events["payload"] = EventTermCfg(
        func=xdr.payload_whole_body_com,
        mode="reset",
        params={
            "mass_range": PAYLOAD_KG,
            **COM_SHIFT,
            "zero_frac": PAYLOAD_ZERO_FRAC,
            "corner_frac": PAYLOAD_CORNER_FRAC,
            "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
        },
    )
    if "foot_friction" in train.events:
        cfg.events["foot_friction"] = copy.deepcopy(train.events["foot_friction"])

    # Terrain: Robust3's training terrain, every env on a random row.
    gen = copy.deepcopy(
        dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg().scene.terrain.terrain_generator
    )
    cfg.scene.terrain.terrain_generator = gen
    cfg.scene.terrain.max_init_terrain_level = gen.num_rows - 1

    # Commands: forward 0..vmax, half straight, a few standing.
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x = (0.0, float(vmax))
    tw.ranges.lin_vel_y = (-0.3, 0.3)
    tw.ranges.ang_vel_z = (-0.5, 0.5)
    tw.ranges.heading = None
    tw.heading_command = False
    tw.rel_heading_envs = 0.0
    tw.rel_world_envs = 0.0
    tw.rel_forward_envs = 0.5
    tw.rel_standing_envs = 0.05
    tw.rel_atcap_envs = 0.0
    tw.resampling_time_range = (3.0, 6.0)

    cfg.episode_length_s = PROBE_EPISODE_S
    return cfg


def dhav1w_estimator_probe_robust3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Probe env for Robust3 (gallop, 12-frame actor) at its 7.5 m/s limit."""
    return estimator_probe_env_cfg(dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg, ROBUST3_VMAX)


def dhav1w_estimator_probe_sprint8_hist12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Probe env for sprint8 B (trot, 12-frame actor) at 6.5 m/s."""
    return estimator_probe_env_cfg(dhav1w_highspeed_stride3_gait_sprint8_hist12_env_cfg, SPRINT8_B_VMAX)

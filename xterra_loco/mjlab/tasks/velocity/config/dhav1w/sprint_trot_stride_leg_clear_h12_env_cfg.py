"""SprintTrotStrideLegClear: SprintTrotStride (resumed from model_34800) with a
lateral clearance margin between the legs of each left-right pair.

Why (model_34800, SprintTrotStride run 2026-11-16_03-58-48):

- In the custom eval (MuJoCo CPU) the rear legs hit each other on 0.4-3.3 %
  of steps at speed (RL/RR wheels and calves, up to 617 N; 33196: none).
- In this task's sim (flat, no payload) the rear axles run 0.091 / 0.079 m
  from the body's centre line at 5.5 / 6.5 m/s (33196: 0.116 / 0.100; default
  stance 0.1975). Each calf sits 6.1 cm inboard of its axle (``dhav1w.xml``:
  axle site y 0.046, calf capsule radius 0.015), so 34800 leaves ~6.0 / 3.6 cm
  between the rear calves (p10 at 6.5 m/s: 1.8 cm). The front pair keeps
  >= 0.131 m.
- The existing terms see this but charge too little near the collision point:
  ``stance_width`` (-0.4, linear in the half-width below 0.17 m) costs 34800
  ~0.5 /s more than 33196 at 5.5 m/s, at the same rate per cm whether the gap
  is 15 cm or 2 cm; ``joint_pos_penalty`` fades 90 % above 4.2 m/s;
  ``joint_deviation_hip`` (-0.1, L1) is ~0.05 /s. ``self_collision`` charges
  the hits themselves, but at 0.1-0.4 % of steps no per-hit penalty is large
  enough to shape the gait.

``leg_pair_clearance``: ``((min_gap - gap) / scale)^2`` per pair, ``gap`` the
axle-to-axle lateral distance in the base frame, below ``LEG_GAP_MIN``.
Quadratic, so it is nearly free just under the margin and grows as the legs
close in. Only one reward is added, so an H12 checkpoint resumes as is.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES, LEG_ORDER
from .sprint_trot_stride_h12_env_cfg import dhav1w_sprint_trot_stride_h12_env_cfg

LEG_PAIRS = (("FL", "FR"), ("RL", "RR"))
# axle-to-axle lateral distance (this task's sim, flat, no payload): model_33196
# (no leg-leg contact in the eval) rear 0.288 / 0.232 / 0.200 m at 4.5 / 5.5 /
# 6.5 m/s, front >= 0.274; model_34800 rear 0.240 / 0.182 / 0.158 m. The margin
# sits just above 33196's fastest gait, so it pays little
# ((0.02 / 0.03)^2 = 0.44 /s at 6.5 m/s), while 34800's rear pays ~1.9 /s at
# 5.5 and ~4.3 /s at 6.5 m/s, the size of stance_retraction (1.9 /s).
LEG_GAP_MIN = 0.22  # [m] both pairs
LEG_GAP_SCALE = 0.03  # [m]
LEG_GAP_WEIGHT = -1.0


def dhav1w_sprint_trot_stride_leg_clear_h12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTrotStride + a quadratic left-right leg clearance penalty."""
    cfg = dhav1w_sprint_trot_stride_h12_env_cfg(play=play)

    idx = {leg: i for i, leg in enumerate(LEG_ORDER)}
    cfg.rewards["leg_pair_clearance"] = RewardTermCfg(
        func=xr.leg_pair_clearance, weight=LEG_GAP_WEIGHT,
        params={
            "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
            "pairs": tuple((idx[l], idx[r]) for l, r in LEG_PAIRS),
            "min_gap": LEG_GAP_MIN,
            "scale": LEG_GAP_SCALE,
        },
    )
    return cfg

"""``fall_penalty_env_cfg`` plus HOUND's episode state continuation and start ramp.

HOUND (Shin et al., arXiv 2312.17507, Sec. III-E.3) starts 25% of episodes
from the previous episode's final state, with the new command at most 2 m/s
from the old one, and ramps the command over the first second of the other
75%, which start from rest. Without it every episode starts from a stop, so a
policy rarely sees a command change while already running fast (only the
4.5 s twist resamples do that).

Added on top of :func:`.fall_penalty_env_cfg.dhav1w_velocity_estimator_fall_penalty_env_cfg`:

* ``commands["continuation"]`` (:class:`mdp.EpisodeContinuationCommandCfg`,
  after ``twist``): restores the stored state (robot qpos/qvel, obs history,
  last actions), limits the continuing command change to 2 m/s, and ramps the
  command of every other episode over 1 s. It feeds no observation.
* ``curriculum["episode_continuation"]``: the capture hook (runs before
  ``sim.reset``). It does not move the speed cap; ``speed_from_tracking`` keeps
  deciding that from tracking, as before.

Only time-out endings on the flat column, upright and with level axles,
continue; they are put back on their flat tile. The actor, critic, actions,
rewards and every other term are unchanged, so a checkpoint of the parent task
resumes or warm-starts onto this one.

These are HOUND's values, not tuned for DHAV-Hy.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import DHAV1W_WHEEL_RADIUS
from xterra_loco.mjlab.tasks.velocity import mdp
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums

from .fall_penalty_env_cfg import dhav1w_velocity_estimator_fall_penalty_env_cfg


def dhav1w_episode_continuation_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_velocity_estimator_fall_penalty_env_cfg(play=play)
    if play:  # evaluation: every episode starts as configured, no carried state
        return cfg
    cfg.commands["continuation"] = mdp.EpisodeContinuationCommandCfg(
        continue_prob=0.25,
        max_cmd_change=2.0,
        ramp_time_s=1.0,
        terrain_names=("flat",),
        wheel_radius=DHAV1W_WHEEL_RADIUS,
    )
    cfg.curriculum["episode_continuation"] = CurriculumTermCfg(
        func=curriculums.episode_continuation,
        params={"command_name": "continuation"},
    )
    return cfg


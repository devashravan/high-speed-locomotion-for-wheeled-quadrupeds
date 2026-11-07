"""``velocity_estimator_new_env_cfg`` plus a one-off penalty when an episode fails.

The study's M3bEst / M3Est runs end about one episode in five in a fall
(``Episode_Termination/fell_over`` ~0.6 vs ``time_out`` ~2.7), and the speed
cap stops rising at the curriculum's fall gate (``fall_frac`` ~0.07 against
``max_fall_frac_up`` 0.08). Without a penalty a fall costs only the future
reward the critic would have bootstrapped, which shrinks as the episode's
remaining reward gets small or negative (CLAUDE.md 4.1.6: falling early can
pay).

``fall_penalty`` pays ``weight x dt`` = -200 x 0.02 = -4 on the step a
non-timeout termination fires (``fell_over``, ``base_contact``,
``bad_root_state``; mjlab's ``is_terminated`` excludes ``time_out``), i.e.
roughly the discounted value of the ~2 s horizon gamma 0.99 sees. Nothing
else changes, so a policy trained on the parent env resumes or warm-starts
onto this one.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.reward_manager import RewardTermCfg

from .velocity_estimator_new_env_cfg import dhav1w_velocity_estimator_new_env_cfg

FALL_PENALTY_WEIGHT = -200.0


def dhav1w_velocity_estimator_fall_penalty_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_velocity_estimator_new_env_cfg(play=play)
    cfg.rewards["fall_penalty"] = RewardTermCfg(func=envs_mdp.is_terminated, weight=FALL_PENALTY_WEIGHT)
    return cfg

"""The sprint5 env with ``sprint_speed`` capped at the command.

Why: hybrid eval of the sprint5 run (``m3bestv2conts6_sprint5xml``,
model_8100, sim2sim on flat ground) uses its legs for every command from
3.5 m/s up, but runs one gait at ~4.3-4.8 m/s whatever the command:

    cmd vx    3.5   3.75  4.0   4.25  4.5   5.0
    mean vx   4.33  4.57  4.72  4.76  4.78  4.74
    leg share 0.33  0.38  0.41  0.43  0.44  0.45

``sprint_speed`` paid ``v - 3.0`` up to 6 m/s on any command >= 3.5, so at a
3.5 command the 0.83 m/s overshoot earned ~+0.83 per step, against a tracking
loss of only ~0.33. The overshoot is also what keeps the speed exam from
promoting (at-cap commands 3.5-3.9). With ``cap_at_command`` the term pays
``min(v, cmd) - 3.0``: reaching the command still pays, overshoot does not.

Only that reward parameter changes, so a sprint / sprint5 checkpoint resumes
onto it.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint5_env_cfg import dhav1w_sprint5_env_cfg


def dhav1w_sprint5_capped_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """The sprint5 env with ``sprint_speed`` paying at most the command."""
    cfg = dhav1w_sprint5_env_cfg(play=play)
    term = cfg.rewards["sprint_speed"]
    term.params = {**term.params, "cap_at_command": True}
    return cfg

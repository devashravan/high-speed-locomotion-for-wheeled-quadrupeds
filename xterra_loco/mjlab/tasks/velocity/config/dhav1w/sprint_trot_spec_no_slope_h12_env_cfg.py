"""SprintTrotSpecNoSlope with a 12-frame actor history (0.24 s at 50 Hz, was 6).

The actor sees only proprioception, so the payload (10-20 kg, whole-body COM
shifted), the wheel friction that changes within an episode and the push it
is recovering from have to be inferred from how the robot responded over the
history window. Six frames are 0.12 s, shorter than one 0.1-0.2 s push.

Only ``history_length`` of the actor group changes: same terms, order, scales,
noise and clips, so the one-step frame stays the deploy contract (60 values,
term-major). The input grows 360 -> 720, so the network differs from a 6-frame
checkpoint's. The paired runner (:mod:`.moe_blend_sym_h12_rl_cfg`) widens such
a checkpoint at load with the policy unchanged (:mod:`xterra_loco.mjlab.rl.history_widen`),
so a SprintTrotSpecNoSlopeBlend checkpoint resumes onto it.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_spec_no_slope_env_cfg import dhav1w_sprint_trot_spec_no_slope_env_cfg

ACTOR_HISTORY_LEN = 12  # frames (was 6)


def dhav1w_sprint_trot_spec_no_slope_h12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTrotSpecNoSlope with a 12-frame actor history."""
    cfg = dhav1w_sprint_trot_spec_no_slope_env_cfg(play=play)
    cfg.observations["actor"].history_length = ACTOR_HISTORY_LEN
    return cfg

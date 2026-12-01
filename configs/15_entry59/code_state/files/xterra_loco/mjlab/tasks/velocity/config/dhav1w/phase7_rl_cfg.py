"""Use the demonstrated entry only at training time; the exported actor stays blind."""

from .phase5_rl_cfg import dhav1w_phase5_ppo_runner_cfg


def dhav1w_phase7_entry_ppo_runner_cfg():
    cfg = dhav1w_phase5_ppo_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.entry_ppo:EntryPPO"
    return cfg

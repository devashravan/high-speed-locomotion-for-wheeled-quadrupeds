"""Small PPO updates while adapting the stage-5 Soup actor to evaluator physics."""

from .phase3_sprint2_rl_cfg import dhav1w_phase3_sprint2_ppo_runner_cfg


def dhav1w_phase5_ppo_runner_cfg():
    cfg = dhav1w_phase3_sprint2_ppo_runner_cfg(stage=5)
    cfg.experiment_name = "mjlab/dhav1w_ps_speed"
    cfg.algorithm.learning_rate = 1e-4
    cfg.algorithm.desired_kl = 0.005
    cfg.save_interval = 50
    return cfg

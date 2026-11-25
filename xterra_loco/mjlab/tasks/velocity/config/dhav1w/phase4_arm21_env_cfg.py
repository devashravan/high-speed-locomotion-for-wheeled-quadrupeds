"""Phase4-Arm21W2A (25 Nov): velocity tracking by command-relabelled distillation of Arm20g @395.

The task is the Arm20g env plus a held-command lane (U(2.5, 5.5) m/s held 6-10 s on flat, unloaded, straight robots).
Training is not PPO: xterra_loco.mjlab.rl.relabel_bc.RelabelBCPPO clones a frozen Arm20g teacher fed the calibrated
forward command (BC + DAgger). See CHANGES.md, section "25 Nov: velocity tracking by command-relabelled distillation"."""
import torch

from .phase4_arm20g_env_cfg import arm20g_env_cfg, arm20g_runner_cfg

ITERS = 100
TC_LANE = (2.5, 5.5)


T2_FRAC, T2_RANGE, T2_HOLD = 1.0, (2.5, 5.0), (6.0, 10.0)   # Branch T2 exposure lane (ChatGPT Round 76)


def _t2_cmd_class(rng=None):
    R = tuple(rng) if rng is not None else None
    from dataclasses import dataclass

    from .phase4_arm20a_env_cfg import Arm20aCommand, Arm20aCommandCfg

    class Arm21T2Command(Arm20aCommand):
        """Branch T2 exposure lane: at a resample, a share of the flat, unloaded, non-dash, non-standing envs get a straight
        U(2.5, 5) m/s command held U(6, 10) s. Every other lane unchanged."""

        def _resample_command(self, env_ids):
            super()._resample_command(env_ids)
            if env_ids.numel() == 0:
                return
            env = self._env
            _, col = self.current_tiles()
            loaded = getattr(env, "_xt_loaded", torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
            sel = (col[env_ids] == self.flat_col) & ~loaded[env_ids] & ~self.is_dash_env[env_ids] \
                & ~self.is_standing_env[env_ids] & (torch.rand(env_ids.numel(), device=self.device) < T2_FRAC)
            ids = env_ids[sel]
            if ids.numel() == 0:
                return
            u = torch.rand(ids.numel(), device=self.device)
            lo, hi = R if R is not None else T2_RANGE
            self.vel_command_b[ids, 0] = lo + u * (hi - lo)
            self.vel_command_b[ids, 1:] = 0.0
            self.vel_command_w[ids] = self.vel_command_b[ids]
            self.is_heading_env[ids] = False
            self.is_world_env[ids] = False
            for flag in ("is_atcap_env", "is_sprint_env"):
                f = getattr(self, flag, None)
                if f is not None:
                    f[ids] = False
            self.time_left[ids] = T2_HOLD[0] + torch.rand(ids.numel(), device=self.device) * (T2_HOLD[1] - T2_HOLD[0])

    @dataclass(kw_only=True)
    class Arm21T2CommandCfg(Arm20aCommandCfg):
        def build(self, env):
            return Arm21T2Command(self, env)

    return Arm21T2CommandCfg


def arm21_runner_cfg(name):
    import os
    cfg = arm20g_runner_cfg()
    cfg.experiment_name = f"mjlab/dhav1w_phase4_{name}"
    cfg.max_iterations = ITERS
    lr = os.environ.get("XT_A21_LR")                      # revised recipe (ChatGPT Round 75): e.g. 3e-5, set at launch
    if lr:
        cfg.algorithm.learning_rate = float(lr)
    return cfg


def arm21w2a_env_cfg(play=False):
    """W2A (25 Nov, ChatGPT Round 86): Arm20g env + W1c's 2.5-5.5 m/s held-command lane, NO extra reward. The rewards
    are irrelevant (no PPO step; xterra_loco.mjlab.rl.relabel_bc trains the actor by command-relabelled BC)."""
    cfg = arm20g_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = _t2_cmd_class(TC_LANE)(**vars(cfg.commands["twist"]))
    return cfg


def arm21w2a_runner_cfg():
    cfg = arm21_runner_cfg("arm21w2a")
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:RelabelBCPPO"
    cfg.save_interval = 15
    return cfg

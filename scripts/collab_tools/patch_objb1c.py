"""Objective B1c (27 Nov, the team lead "Yes, rerun"; Codex 115: "add a weak low-delay anchor if that slice regresses"):
B1b + a BC hold on the LOW-DELAY episodes only. Idempotent; apply after patch_objb1.py and patch_objb1b.py.

rl/joint_bc.py
  XT_B_BCMASK=1 (not in sprint-mask mode): the BC term of JointBCPPO uses the per-transition mask recorded from
  extras[anchor_mask_key] (EstimatorPPO's masked-anchor recorder, here "b1_bc_mask") instead of "every non-yaw sample".
  PPO still trains on every sample. Logged: b1_bc_frac (share of samples under the hold).
phase4_arm21s_env_cfg.py
  _b1c_mask_term     publishes extras["b1_bc_mask"] = (episode lag <= XT_B_BC_LAGMAX, default 2 steps = 10 ms).
  arm21b1c_env_cfg   = arm21b1b_env_cfg + that term.
  arm21b1c_runner_cfg = arm21b1_runner_cfg + anchor_mask_key "b1_bc_mask".
Registers xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1c.
The hold strength is XT_Y_BC (lambda) and the hold target XT_Y_ANCHOR, both set by the launch script.
Usage: patch_objb1c.py <repo root containing xterra_loco/>"""
import os
import sys

root = sys.argv[1]
d = os.path.join(root, "xterra_loco", "mjlab", "tasks", "velocity", "config", "dhav1w")

# ---------------- rl/joint_bc.py ----------------
p = os.path.join(root, "xterra_loco", "mjlab", "rl", "joint_bc.py")
s = open(p, encoding="utf-8", newline="").read()
if "XT_B_BCMASK" in s:
    print("already patched: joint_bc.py")
else:
    eol = "\r\n" if "\r\n" in s else "\n"
    old = ('        loss_dict = super().update()\n'
           '        if self._s_mode and "xt_bc" in self.storage.observations.keys():\n'
           '            del self.storage.observations["xt_bc"]\n').replace("\n", eol)
    new = ('        # Objective B1c: BC only on the transitions the env flags (low-delay episodes); PPO on every sample\n'
           '        if os.environ.get("XT_B_BCMASK", "0") == "1" and not self._s_mode:\n'
           '            mb = self._anchor_mask_buf.clone().bool()                          # [T, N]\n'
           '            self.storage.observations["xt_bc"] = mb.float().unsqueeze(-1)\n'
           '            s_info = {"b1_bc_frac": float(mb.float().mean())}\n'
           '        loss_dict = super().update()\n'
           '        if "xt_bc" in self.storage.observations.keys():\n'
           '            del self.storage.observations["xt_bc"]\n').replace("\n", eol)
    assert s.count(old) == 1, "joint_bc.py anchor not found"
    open(p, "w", encoding="utf-8", newline="").write(s.replace(old, new))
    print("patched: joint_bc.py (XT_B_BCMASK)")

ENV = '''

# ===================== Objective B1c (27 Nov): B1b + BC hold on the low-delay episodes =====================
B1C_LAGMAX = int(os.environ.get("XT_B_BC_LAGMAX", 2))


def _b1c_mask_term(env):
    """extras["b1_bc_mask"]: this env's episode lag is <= B1C_LAGMAX physics steps. Terminates nothing."""
    lag = getattr(env, "_xt_b1_lag", None)
    if lag is None:
        m = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    else:
        m = lag <= B1C_LAGMAX
    env.extras["b1_bc_mask"] = m
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def arm21b1c_env_cfg(play=False):
    cfg = arm21b1b_env_cfg(play)
    if play:
        return cfg
    cfg.terminations["b1_bc_mask"] = TerminationTermCfg(func=_b1c_mask_term)
    return cfg


def arm21b1c_runner_cfg():
    cfg = arm21b1_runner_cfg()
    cfg.algorithm.anchor_mask_key = "b1_bc_mask"
    return cfg
'''

REG = '''

from .phase4_arm21s_env_cfg import arm21b1c_env_cfg, arm21b1c_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1c",
    env_cfg=arm21b1c_env_cfg(),
    play_env_cfg=arm21b1c_env_cfg(play=True),
    rl_cfg=arm21b1c_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
'''

for name, text, mark in (("phase4_arm21s_env_cfg.py", ENV, "def arm21b1c_env_cfg"), ("__init__.py", REG, "Phase4-ObjB1c")):
    p = os.path.join(d, name)
    s = open(p, encoding="utf-8", newline="").read()
    if mark in s:
        print("already patched:", name)
        continue
    eol = "\r\n" if "\r\n" in s else "\n"
    open(p, "w", encoding="utf-8", newline="").write(s.rstrip("\r\n") + eol + text.replace("\n", eol))
    print("patched:", name)

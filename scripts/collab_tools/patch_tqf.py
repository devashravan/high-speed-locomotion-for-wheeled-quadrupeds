"""One-off (26 Nov, ChatGPT Round 103 TQFit, the team lead "Yes, start both"): multi-substep torque-matching wheel labels.
* env (phase4_arm21s_env_cfg.py): _envelope_scale reset event (every actuator's saturation_effort = nominal x XT_TQF_ENV,
  written in place so fused groups see it; added after the motor-law event); _tqf_term hook (installs a sim.step wrapper
  that, before each physics substep, records each wheel's speed w_k and the torque it gets under the scaled DC line
  tau_k = clip(0.5 (w* - w_k), s lo_k, s hi_k), and the 95 %-of-NOMINAL feasible target bounds; after the policy step
  it publishes per env the fitted wheel action a = clip(mean_k(w_k + tau_k / 0.5), max_k lb_k, min_k ub_k) / 5).
  arm21tqf_env_cfg = Arm21TQS env + both.
* rl/relabel_bc.py: TQFIT_SHARED dict; TQFitBCPPO(WheelProjBCPPO): labels = teacher (clone) for legs, fitted wheel
  actions written into the stored labels in process_env_step (after the physics substeps); teacher execution noise x
  XT_TQF_NOISE; loss legs + XT_TQ_WWHEEL x wheels (WheelProjBCPPO.update).
Registers Phase4-Arm21TQF. Idempotent."""
ROOT = r"D:\inter iit\own-fast\xterra_loco\mjlab"
p = ROOT + r"\rl\relabel_bc.py"
s = open(p, encoding="utf-8").read()
if "class TQFitBCPPO" not in s:
    s = s.rstrip("\n") + '''


# ---------------------------------------------------------------------------------------------------------------------
# TQFit (26 Nov, ChatGPT Round 103): the clone holds 6.37 m/s under a 90 % APPLIED envelope but only 6.13 with a 90 %
# policy-rate wheel projection. Label the wheels with the single held target that best reproduces the torque the wheel
# actually received over the 4 physics substeps under the 90 % envelope (computed env-side, see phase4_arm21s_env_cfg
# _tqf_term), constrained to <= 95 % of the nominal limit at every substep. Legs keep the teacher (clone) labels.
TQFIT_SHARED: dict = {}


class TQFitBCPPO(WheelProjBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        self._tqf_noise = float(os.environ.get("XT_TQF_NOISE", "0.3"))
        self._tqf_n = 0
        self._tqf_dev = 0.0

    def _posture_labels(self, obs):
        lab, sd, _ = PostureBCPPO._posture_labels(self, obs)
        return lab, sd * self._tqf_noise, torch.ones(lab.shape[0], device=lab.device)

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        lab = TQFIT_SHARED.get("label")
        if lab is not None and self._lab is not None and lab.shape[0] == self._lab.shape[1]:
            step = self.storage.step
            d = (self._lab[step][:, 3::4] - lab).abs().mean()
            self._lab[step][:, 3::4] = lab.to(self._lab.device)
            self._tqf_dev += float(d)
            self._tqf_n += 1
        super().process_env_step(obs, rewards, dones, extras)

    def update(self) -> dict[str, float]:
        out = super().update()
        out["tqf_label_shift_wheels"] = self._tqf_dev / max(self._tqf_n, 1)
        self._tqf_dev, self._tqf_n = 0.0, 0
        return out
'''
    open(p, "w", encoding="utf-8", newline="").write(s)
    print("relabel_bc patched")

q = ROOT + r"\tasks\velocity\config\dhav1w\phase4_arm21s_env_cfg.py"
t = open(q, encoding="utf-8").read()
if "arm21tqf_env_cfg" not in t:
    t = t.rstrip("\n") + '''


# ---------------------------------------------------------------------------------------------------------------------
# TQFit env side (26 Nov, ChatGPT Round 103)
TQF_ENV = float(os.environ.get("XT_TQF_ENV", 0.90))


def _envelope_scale(env, env_ids, scale: float = 0.9):
    """Reset event: every actuator's saturation_effort = its nominal x scale (in place: fused groups alias these)."""
    robot = env.scene["robot"]
    for a in robot.actuators:
        sat = getattr(a, "saturation_effort", None)
        if sat is None or not torch.is_tensor(sat):
            continue
        if not hasattr(a, "_xt_sat_nom"):
            a._xt_sat_nom = sat.detach().clone()
        ids = env_ids if env_ids is not None else slice(None)
        sat[ids] = a._xt_sat_nom[ids] * scale


class _TQFState:
    def __init__(self, env):
        robot = env.scene["robot"]
        names = robot.joint_names
        self.wids = [names.index(f"{l}_wheel_joint") for l in ("FL", "FR", "RL", "RR")]
        n, d = env.num_envs, env.device
        self.s1 = torch.zeros(n, 4, device=d)
        self.ub = torch.full((n, 4), 1e9, device=d)
        self.lb = torch.full((n, 4), -1e9, device=d)
        self.k = 0
        self.step = -1


def _tqf_install(env):
    st = getattr(env, "_xt_tqf", None)
    if st is not None:
        return st
    st = env._xt_tqf = _TQFState(env)
    orig = env.sim.step

    def step(*a, **kw):
        data = env.scene["robot"].data
        w = data.joint_vel[:, st.wids]
        wt = data.joint_vel_target[:, st.wids]
        wc = w.clamp(-90.0, 90.0)
        hi = torch.clamp(14.0 * (1.0 - wc / 45.0), max=14.0)
        lo = torch.clamp(14.0 * (-1.0 - wc / 45.0), min=-14.0)
        tau = torch.maximum(torch.minimum(0.5 * (wt - w), TQF_ENV * hi), TQF_ENV * lo)
        st.s1 = st.s1 + w + tau / 0.5
        st.ub = torch.minimum(st.ub, w + torch.where(hi > 0, 0.95 * hi, hi) / 0.5)
        st.lb = torch.maximum(st.lb, w + torch.where(lo < 0, 0.95 * lo, lo) / 0.5)
        st.k += 1
        return orig(*a, **kw)
    env.sim.step = step
    return st


def _tqf_term(env):
    """Publishes the fitted wheel actions of the policy step that just ran (TQFIT_SHARED), returns zeros."""
    from xterra_loco.mjlab.rl.relabel_bc import TQFIT_SHARED
    st = _tqf_install(env)
    if st.step != env.common_step_counter:
        st.step = env.common_step_counter
        if st.k > 0:
            fit = st.s1 / st.k
            ub = torch.maximum(st.ub, st.lb)
            fit = torch.minimum(torch.maximum(fit, st.lb), ub).clamp(-45.0, 45.0)
            TQFIT_SHARED["label"] = (fit / 5.0).detach().clone()
            _stat(env, "tqf_fit_wheel_target", torch.ones(env.num_envs, dtype=torch.bool, device=env.device),
                  fit.abs().mean(1))
        st.s1 = torch.zeros_like(st.s1)
        st.ub = torch.full_like(st.ub, 1e9)
        st.lb = torch.full_like(st.lb, -1e9)
        st.k = 0
    return torch.zeros(env.num_envs, device=env.device)


def arm21tqf_env_cfg(play=False):
    """TQFit: Arm21TQS env with every actuator at XT_TQF_ENV of nominal and the fitted-wheel-label hook."""
    from mjlab.managers.event_manager import EventTermCfg
    cfg = arm21tqs_env_cfg(play)
    if play:
        return cfg
    cfg.events["envelope_scale"] = EventTermCfg(func=_envelope_scale, mode="reset", params={"scale": TQF_ENV})
    cfg.rewards["tqf_hook"] = RewardTermCfg(func=_tqf_term, weight=1e-9)
    return cfg


def arm21tqf_runner_cfg():
    """TQFit (rl/relabel_bc.py TQFitBCPPO): BC of the clone's legs + fitted wheel targets; no PPO."""
    from .phase4_arm21y_env_cfg import arm21ys_runner_cfg
    cfg = arm21ys_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:TQFitBCPPO"
    cfg.save_interval = 5
    return cfg
'''
    open(q, "w", encoding="utf-8", newline="").write(t)
    print("env cfg patched")

r = ROOT + r"\tasks\velocity\config\dhav1w\__init__.py"
u = open(r, encoding="utf-8").read()
if "Arm21TQF\"" not in u:
    old = "arm21tqh_env_cfg, arm21rtpd_runner_cfg  # noqa: E402"
    assert old in u
    u = u.replace(old, "arm21tqh_env_cfg, arm21rtpd_runner_cfg, arm21tqf_env_cfg, arm21tqf_runner_cfg  # noqa: E402")
    u = u.rstrip("\n") + (
        "\n\nregister_mjlab_task(\n    task_id=\"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21TQF\",\n"
        "    env_cfg=arm21tqf_env_cfg(),\n    play_env_cfg=arm21tqf_env_cfg(play=True),\n"
        "    rl_cfg=arm21tqf_runner_cfg(),\n    runner_cls=Dhav1wVelocityRunner,\n)\n")
    open(r, "w", encoding="utf-8", newline="").write(u)
    print("registered")

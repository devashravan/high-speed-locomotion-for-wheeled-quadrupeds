"""m27 (4 Dec, objective 5, team lead: "fix this acceleration ... if the command is 7 i have to stride ASAP"; "Yes, set
up m27"). On top of the m26 sources (env cfg + joint_bc), all switches off by default:

Env
  XT_W7_MIX="low_frac,low_lo,low_hi,out_frac,out_w": at every reset one draw per env: u < low_frac -> W uniform in
      [low_lo, low_hi]; low_frac <= u < low_frac + out_frac -> W = out_w; else the scheduled range (XT_W5_SCHED).
      Disjoint cohorts (m26's XT_W5_OUT stays available but m27 leaves it empty).
  XT_M27_L="frac,hold_lo,hold_hi,vx_lo,vx_hi,win": LAUNCH LANE. At a fresh episode start (command_counter == 0) a share
      `frac` of the plain rows (not dash / standing / sprint / exam) on the FLAT tile with no payload stand at zero
      command for U(hold_lo, hold_hi) s, then get a straight step command vx ~ U(vx_lo, vx_hi), wz = vy = 0 (the
      evaluator's dash: settled stand, then a step). The command is held for `win` + 1-3 s, then normal resampling.
      Launch WINDOW = [hold, hold + win) s of such an episode.
  XT_M27_W_PROG  (> 0): reward + w * clip(vx_body / vx_cmd, 0, 1) on launch-window rows (dense, capped progress).
  XT_M27_W_PITCH (> 0): cost - w * clip((|pitch| - XT_M27_PITCH_OK) / 2, 0, 3)^2 on launch-window rows (deg; nose
      down and nose up; team lead: launch dip <= 3-4 deg, no nose-up).
  XT_M27_W_H     (> 0): cost - w * clip((0.40 - h) / 0.05, 0, 2)^2 on launch-window rows (Arm20a launch-height form).
  extras["m27_launch_mask"] = launch-window rows (published by an always-False termination term, like b4_jit_mask).
TrackBC
  XT_M27_LBCW (default 1): copy-weight multiplier on rows recorded in the launch window (0 = BC-free, PPO decides the
      launch there; m26 copied g1 on every row at lambda 1000, so a reward alone could not move the launch).
Stats (d2 stats): m27_lane_of_resets, m27_win_frac, m27_win_vx, m27_win_prog, m27_win_pitch, m27_win_pitch_over,
      m27_vx_1s, m27_vx_2s, m27_win_h, w7_W; TrackBC: d2_frac_m27_launch, m27_buf_frac.
Usage: python patch_m27.py <env_src> <env_dst> <bc_src> <bc_dst>"""
import sys

env_src, env_dst, bc_src, bc_dst = sys.argv[1:5]
s = open(env_src, encoding="utf-8").read()

CONSTS = '''W7_MIX = tuple(float(v) for v in os.environ.get("XT_W7_MIX", "").split(",") if v)    # m27: low_frac, lo, hi, out_frac, out_w
M27_L = tuple(float(v) for v in os.environ.get("XT_M27_L", "").split(",") if v)      # m27: frac, hold lo/hi, vx lo/hi, win
M27_W_PROG = float(os.environ.get("XT_M27_W_PROG", "0"))
M27_W_PITCH = float(os.environ.get("XT_M27_W_PITCH", "0"))
M27_PITCH_OK = float(os.environ.get("XT_M27_PITCH_OK", "3.0"))
M27_W_H = float(os.environ.get("XT_M27_W_H", "0"))
'''

W7 = '''    if W7_MIX:                                   # m27: disjoint low-W and out-W cohorts
        u7 = torch.rand(k, device=dev)
        lo7 = W7_MIX[1] + (W7_MIX[2] - W7_MIX[1]) * torch.rand(k, device=dev)
        w = torch.where(u7 < W7_MIX[0], lo7, w)
        w = torch.where((u7 >= W7_MIX[0]) & (u7 < W7_MIX[0] + W7_MIX[3]), torch.full_like(w, W7_MIX[4]), w)
    env._xt_w5[env_ids] = w
'''

UPD = '''                    super()._update_command()
                    m27 = self._env.__dict__.get("_xt_m27")             # m27: launch lane (stand, then a straight step)
                    if m27 is not None and bool(m27["on"].any()):
                        il = m27["on"].nonzero(as_tuple=False).flatten()
                        tl = self._env.episode_length_buf[il].float() * self._env.step_dt
                        go = tl >= m27["hold"][il]
                        c = self.vel_command_b
                        c[il, 0] = torch.where(go, m27["vx"][il], torch.zeros_like(tl)).to(c.dtype)
                        c[il, 1] = 0.0
                        c[il, 2] = 0.0
                    sh = self._env.__dict__.get("_xt_d2_slope_hd")'''

RES = '''                    if M27_L:                                           # m27: launch lane on fresh flat unloaded rows
                        m27 = _m27_state(e)
                        m27["on"][env_ids] = False
                        fresh = self.command_counter[env_ids] == 0              # reset() zeroes it before _resample
                        # smoke 1: plain rows on the flat tile are only 0.2 % of fresh resets (the flat tile's resets are
                        # taken by the dash / sprint / exam lanes) -> the lane takes ANY fresh flat row that is not a
                        # standing row and clears its dash / sprint / exam flags
                        # Codex 244: at reset current_tiles() reads the pre-reset pose -> use the ASSIGNED spawn column;
                        # smoke 3 (assigned column, protected rows excluded): only 0.29 % of fresh resets qualify (the
                        # flat tile's fresh rows are mostly the protected pure-sprint cohort) -> protected rows may join
                        # the lane; their _xt_pure flag stays set (no payload / pushes: a clean launch), the dash flag is
                        # cleared so they take the 12 s terrain timeout (longer than hold + window + hold-on, 6.5 s)
                        tn7 = tuple(e.cfg.scene.terrain.terrain_generator.sub_terrains)
                        fl7 = e.scene.terrain.terrain_types[env_ids] == tn7.index("flat")
                        cand7 = fresh & fl7 & ~self.is_standing_env[env_ids]
                        pk7 = cand7 & (torch.rand(env_ids.numel(), device=self.device) < M27_L[0])
                        ld7 = getattr(e, "_xt_loaded", None)
                        if ld7 is not None:
                            pk7 &= ~ld7[env_ids]
                        il7 = env_ids[pk7]
                        nl7 = il7.numel()
                        if nl7:
                            self.is_dash_env[il7] = False
                            sc7 = getattr(self, "is_sprint_cohort", None)
                            if sc7 is not None:
                                sc7[il7] = False
                            ex7 = getattr(e, "_xt_arm10_exam", None)
                            if ex7 is not None:
                                ex7[il7] = False
                            m27["on"][il7] = True
                            m27["hold"][il7] = M27_L[1] + (M27_L[2] - M27_L[1]) * torch.rand(nl7, device=self.device)
                            m27["vx"][il7] = M27_L[3] + (M27_L[4] - M27_L[3]) * torch.rand(nl7, device=self.device)
                            self.vel_command_b[il7] = 0.0
                            self.vel_command_w[il7] = 0.0
                            self.is_heading_env[il7] = False
                            self.is_world_env[il7] = False
                            for flag in ("is_atcap_env", "is_sprint_env"):
                                f = getattr(self, flag, None)
                                if f is not None:
                                    f[il7] = False
                            st7 = getattr(e, "_xt_a20a_stand", None)
                            if st7 is not None:
                                st7[il7] = 0.0
                            self.time_left[il7] = m27["hold"][il7] + M27_L[5] + 1.0 + 2.0 * torch.rand(nl7, device=self.device)
                            kind[il7] = 4                     # Codex 244: straight-step kind (d_track / d_lin / d_over / braking on)
                            self._d2_set[il7, 0] = m27["vx"][il7]
                            self._d2_set[il7, 1:] = 0.0
                        c7 = e.__dict__.setdefault("_xt_m27_n", torch.zeros(3, device=e.device))
                        c7 += torch.tensor([float(fresh.sum()), float(cand7.sum()), float(nl7)], device=e.device)
                        base = base & ~pk7
                    if D2_OBS_TOP > 0.0:                                # m17'''

REG = '''    if M27_L:                                                             # m27: launch lane terms + mask
        if M27_W_PROG > 0.0:
            r["m27_prog"] = RewardTermCfg(func=_m27_prog, weight=M27_W_PROG)
        if M27_W_PITCH > 0.0:
            r["m27_pitch"] = RewardTermCfg(func=_m27_pitch, weight=-M27_W_PITCH)
        if M27_W_H > 0.0:
            r["m27_height"] = RewardTermCfg(func=_m27_height, weight=-M27_W_H)
        cfg.terminations["m27_launch_mask"] = TerminationTermCfg(func=_m27_mask_term)
    cfg.curriculum["d2_stats"] = CurriculumTermCfg(func=_d2_stats)
'''

FUNCS = '''def _m27_state(env):
    st = env.__dict__.get("_xt_m27")
    if st is None:
        n, dev = env.num_envs, env.device
        st = env._xt_m27 = {"on": torch.zeros(n, dtype=torch.bool, device=dev), "hold": torch.zeros(n, device=dev),
                            "vx": torch.zeros(n, device=dev)}
    return st


def _m27_tw(env, lag: int = 0):
    """(launch-window mask, seconds since the step) for the m27 launch lane. Rewards use lag=1 (Codex 244: they are
    computed after the episode age was incremented, so the acting observation's age is episode_length_buf - 1); the
    published BC mask uses lag=0 (it labels the NEXT stored observation)."""
    st = env.__dict__.get("_xt_m27")
    t = (env.episode_length_buf - lag).float() * env.step_dt
    if st is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device), t
    ts = t - st["hold"]
    return st["on"] & (ts >= 0.0) & (ts < M27_L[5]), ts


def _m27_pitch_deg(env):
    return torch.rad2deg(torch.asin(env.scene["robot"].data.projected_gravity_b[:, 0].clamp(-1.0, 1.0)))   # + = nose down


def _m27_prog(env):
    m, ts = _m27_tw(env, 1)
    st = _m27_state(env)
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    prog = (vx / st["vx"].clamp(min=0.5)).clamp(0.0, 1.0)
    allm = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    _d2_stat(env, "m27_win_frac", allm, m.float())
    _d2_stat(env, "m27_win_vx", m, vx)
    _d2_stat(env, "m27_win_prog", m, prog)
    _d2_stat(env, "m27_vx_1s", m & (ts >= 0.95) & (ts < 1.05), vx)
    _d2_stat(env, "m27_vx_2s", m & (ts >= M27_L[5] - 0.1), vx)
    return torch.where(m, prog, torch.zeros_like(prog))


def _m27_pitch(env):
    m, _ = _m27_tw(env, 1)
    p = _m27_pitch_deg(env)
    cost = ((p.abs() - M27_PITCH_OK) / 2.0).clamp(0.0, 3.0).square()
    _d2_stat(env, "m27_win_pitch", m, p)
    _d2_stat(env, "m27_win_pitch_over", m, (p.abs() > M27_PITCH_OK).float())
    return torch.where(m, cost, torch.zeros_like(cost))


def _m27_height(env):
    m, _ = _m27_tw(env, 1)
    h = env.scene["robot"].data.root_link_pos_w[:, 2]
    cost = ((0.40 - h) / 0.05).clamp(0.0, 2.0).square()
    _d2_stat(env, "m27_win_h", m, h)
    return torch.where(m, cost, torch.zeros_like(cost))


def _m27_mask_term(env):
    m, _ = _m27_tw(env)
    env.extras["m27_launch_mask"] = m
    c7 = env.__dict__.get("_xt_m27_n")
    if c7 is not None and float(c7[0]) > 0:
        allm = torch.ones(1, dtype=torch.bool, device=env.device)
        _d2_stat(env, "m27_lane_of_resets", allm, (c7[2] / c7[0]).view(1))
        _d2_stat(env, "m27_flat_of_resets", allm, (c7[1] / c7[0]).view(1))
        c7.zero_()
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def arm21d2_runner_cfg():'''

reps = [
    ('W5_OUT = tuple(float(v) for v in os.environ.get("XT_W5_OUT", "").split(",") if v)   # m26: frac, w_lo, w_hi\n',
     'W5_OUT = tuple(float(v) for v in os.environ.get("XT_W5_OUT", "").split(",") if v)   # m26: frac, w_lo, w_hi\n' + CONSTS),
    ('    env._xt_w5[env_ids] = w\n', W7),
    ('''                    super()._update_command()
                    sh = self._env.__dict__.get("_xt_d2_slope_hd")''', UPD),
    ('''                    if D2_OBS_TOP > 0.0:                                # m17''', RES),
    ('    cfg.curriculum["d2_stats"] = CurriculumTermCfg(func=_d2_stats)\n', REG),
    ('def arm21d2_runner_cfg():', FUNCS),
]
for a, b in reps:
    assert s.count(a) == 1, ("env anchor", a[:60], s.count(a))
    s = s.replace(a, b)
open(env_dst, "w", encoding="utf-8", newline="\n").write(s)

s = open(bc_src, encoding="utf-8").read()
breps = [
    ('''        w = w * float(os.environ.get("XT_W5_BCW", "1.0"))   # m24: global copy-weight multiplier (objective 5 PPO arm)
''',
     '''        if "xt_m27l" in obs.keys():                # m27: launch-window rows, copy weight x XT_M27_LBCW (0 = PPO only)
            lm7 = obs["xt_m27l"].reshape(-1) > 0.5
            w = torch.where(lm7, w * float(os.environ.get("XT_M27_LBCW", "1.0")), w)
            sets = dict(sets)
            sets["m27_launch"] = lm7
        w = w * float(os.environ.get("XT_W5_BCW", "1.0"))   # m24: global copy-weight multiplier (objective 5 PPO arm)
'''),
    ('''        super().process_env_step(obs, rewards, dones, extras)

    def update(self) -> dict[str, float]:
''',
     '''        if os.environ.get("XT_M27_L", ""):                             # m27: record the launch-window flag
            st7 = self.storage
            if getattr(self, "_m27_buf", None) is None:
                self._m27_buf = torch.zeros(st7.num_transitions_per_env, st7.num_envs, dtype=torch.bool, device=self.device)
                self._m27_pending = None
            row7 = self._m27_buf[st7.step]
            if self._m27_pending is None:
                row7.zero_()
            else:
                row7.copy_(self._m27_pending)
            m7 = extras.get("m27_launch_mask") if extras else None
            self._m27_pending = (None if m7 is None else
                                 m7.to(row7.device).bool().view(-1) & ~dones.to(row7.device).bool().view(-1))
        super().process_env_step(obs, rewards, dones, extras)

    def update(self) -> dict[str, float]:
'''),
    ('''        if jit_on:
            self.storage.observations["xt_jit"] = self._b4_buf.clone().float().unsqueeze(-1)
''',
     '''        if jit_on:
            self.storage.observations["xt_jit"] = self._b4_buf.clone().float().unsqueeze(-1)
        m27_on = getattr(self, "_m27_buf", None) is not None
        if m27_on:
            self.storage.observations["xt_m27l"] = self._m27_buf.clone().float().unsqueeze(-1)
'''),
    ('''        if jit_on:
            out["b4_jit_frac"] = float(self._b4_buf.float().mean())
''',
     '''        if m27_on:
            out["m27_buf_frac"] = float(self._m27_buf.float().mean())
            if "xt_m27l" in self.storage.observations.keys():
                del self.storage.observations["xt_m27l"]
        if jit_on:
            out["b4_jit_frac"] = float(self._b4_buf.float().mean())
'''),
]
for a, b in breps:
    assert s.count(a) == 1, ("bc anchor", a[:60], s.count(a))
    s = s.replace(a, b)
open(bc_dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

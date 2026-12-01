"""Objective D2 (27 Nov, the team lead "Build it and keep running"; Codex 144 P2 + 145): reward training of b1d_1076 for
the team lead's Objective D list - speed tracking over the whole range (reverse, creep, mid speed, slight overshoot only),
stable turns (yaw first at high speed), no joint past its range in turns, less mid-speed tuck - with command-gated
holds that protect the sprint. Idempotent patch; apply after the B / C / M / D1 patches.

rl/joint_bc.py  + TrackBCPPO(JointBCPPO)   (the block in patch_objd2_alg.txt next to this file)
tasks/.../phase4_arm21s_env_cfg.py  + arm21d2_env_cfg = arm21b1c_env_cfg (delays 0-30 ms) plus
  D cohort (command override at a resample, written like the sprint cohort): XT_D2_FRAC of the flat, non-dash,
    non-standing, non-sprint-cohort envs get, held U(6, 10) s, no heading control:
      1 reverse  (U(-1.0, -0.2), 0, 0)   15 %        2 creep (U(0.2, 1.2), 0, 0)    15 %
      3 low      (U(1.2, 4.0), 0, 0)     10 %        4 mid   (U(4.0, 5.4), 0, 0)    20 %
      5 turn     (U(0.3, 4.5), 0, +-U(0.4, 1.0))  25 %     6 hard turn (U(5.5, 7.0), 0, +-U(0.5, 1.0))  15 %
  rewards (x = forward speed in the base frame, c = command):
    d_track  +W exp(-((x - c) / 0.25)^2)                         cohort kinds 1-4
    d_over   -W min(clamp((sgn(c)(x - c) - 0.05) / 0.25, 0)^2, 1)  cohort kinds 1-4 (speed beyond the command)
    d_yaw    +W (1 or 2 on hard turns) exp(-((wz - c_wz) / 0.25)^2)   cohort kinds 5-6
    d_calf   -W sum_legs [clamp((M - (q_straight - q)) / M, 0, 2)^2 + clamp((M - (q - q_fold)) / M, 0, 2)^2],
             M 0.10 rad, q_straight -0.860, q_fold -2.800, every moving env whose command has |wz| > 0.2
    d_tuckx  -W sum_front clamp((X_MIN - x_axle) / 0.05, 0, 2)^2, x_axle = front axle fore-aft position in the base
             frame (nominal 0.229 m), X_MIN = 0.229 - 0.10; flat, unloaded, straight commands 2 <= c <= 4.5
    d_trackw -W x the Arm20g track-width cost on the same mask (the old a20g_track term stays as it is)
  all weights from XT_D2_W_<NAME>; statistics logged as d2_stats/*.
Registers xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2 (runner Dhav1wVelocityRunner).
Usage: patch_objd2.py <repo root containing xterra_loco/>"""
import os
import sys

root = sys.argv[1]
d = os.path.join(root, "xterra_loco", "mjlab", "tasks", "velocity", "config", "dhav1w")
ALG = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "patch_objd2_alg.txt"), encoding="utf-8").read()

ENV = '''

# ===================== Objective D2 (27 Nov): tracking / turning reward training with command-gated holds =====================
D2_FRAC = float(os.environ.get("XT_D2_FRAC", 0.6))
D2_FRAC_ROUGH = float(os.environ.get("XT_D2_FRAC_ROUGH", 0.0))     # d2b (Codex 146): quota on random_rough free rows
D2_HOLD = (6.0, 10.0)
D2_LAT = float(os.environ.get("XT_D2_LAT", 0.0))                   # m13: share of the flat cohort rows that are pure sideways
D2_LAT_V = tuple(float(v) for v in os.environ.get("XT_D2_LAT_V", "0.15,1.0").split(","))
assert 0.0 <= D2_LAT <= 1.0 and len(D2_LAT_V) == 2 and 0.0 < D2_LAT_V[0] < D2_LAT_V[1] <= 1.5, (D2_LAT, D2_LAT_V)
D2_VEC = float(os.environ.get("XT_D2_VEC", 0.0))                   # m14: share of the flat cohort rows that are COMBINED commands
D2_VEC_VX = tuple(float(v) for v in os.environ.get("XT_D2_VEC_VX", "0.5,6.5").split(","))
assert 0.0 <= D2_VEC <= 1.0 and len(D2_VEC_VX) == 2 and 0.0 < D2_VEC_VX[0] < D2_VEC_VX[1] <= 7.0, (D2_VEC, D2_VEC_VX)
assert D2_LAT + D2_VEC <= 1.0, (D2_LAT, D2_VEC)
D2_TOP = float(os.environ.get("XT_D2_TOP", 0.0))                   # m14: share of the remaining straight flat rows sent to the top band
D2_TOP_VX = tuple(float(v) for v in os.environ.get("XT_D2_TOP_VX", "5.6,7.0").split(","))
assert 0.0 <= D2_TOP <= 1.0 and len(D2_TOP_VX) == 2 and 0.0 < D2_TOP_VX[0] < D2_TOP_VX[1] <= 9.0, (D2_TOP, D2_TOP_VX)
D2_MIX = tuple(float(v) for v in os.environ.get("XT_D2_MIX", "0.15,0.15,0.10,0.20,0.25,0.15").split(","))
D2_W = {k: float(os.environ.get(f"XT_D2_W_{k.upper()}", v)) for k, v in
        (("track", 1.0), ("over", 2.0), ("yaw", 1.0), ("calf", 1.0), ("tuckx", 0.5), ("trackw", 0.35), ("lin", 0.0),
         ("brake", 0.0), ("pitch", 0.0))}
# d2g (28 Nov; tools/d13_fall.txt: a command step from a 6 m/s sprint straight into reverse makes every policy brake at
# 9-12 m/s2 and pitch 9-24 deg nose-down; d2f @1350 / @1399 go over):
#   D2_RAMP_DEC   the speed-tracking terms follow a reference that comes DOWN at this rate (m/s2) instead of the raw
#                 command step, so braking harder than this earns nothing; d_brake charges being ahead of that ramp
#   d_pitch       nose-down pitch beyond 8 deg while the robot is more than 1 m/s faster than its command
#   D2_STOP_FRAC  at a resample, rows already moving faster than 3.5 m/s get reverse / creep / ZERO (kind 7) with this
#                 probability; D2_SPRINT_SHORT = share of sprint-cohort rows whose hold is cut to 3.5-5.5 s so that
#                 a second command arrives while they are at speed (non-dash episodes end at 12 s)
D2_RAMP_DEC = float(os.environ.get("XT_D2_RAMP_DEC", 0.0))
D2_STOP_FRAC = float(os.environ.get("XT_D2_STOP_FRAC", 0.0))
D2_STOP_VX = 3.5
D2_SPRINT_SHORT = float(os.environ.get("XT_D2_SPRINT_SHORT", 0.0))
D2_SIG, D2_FREE = 0.25, 0.05
# d2c (Codex 147): d_over also on every unloaded, non-dash, non-exam straight row commanded 1.5-4.5 m/s that runs with
# an action delay, weight x 1 / 1.5 / 2 at 10 / 20 / 30 ms; cost z^2 up to z = 1, then 2 z - 1 (no flat cap)
D2_OVER_WIDE = os.environ.get("XT_D2_OVER_WIDE", "0") == "1"
D2_OVER_BAND = (1.5, 4.5)
D2_CALF_M, D2_CALF_STRAIGHT, D2_CALF_FOLD = float(os.environ.get("XT_D2_CALF_M", 0.10)), -0.860, -2.800
D2_X_NOM, D2_X_BACK, D2_X_SCALE = 0.229, float(os.environ.get("XT_D2_X_BACK", 0.10)), 0.05
D2_BAND = tuple(float(v) for v in os.environ.get("XT_D2_BAND", "2.0,4.5").split(","))
# d2e (the team lead 27 Nov 23:20: fix only the knee stop in turns at 4-6 m/s and the tuck at 4 m/s):
D2_BAND_TURNS = os.environ.get("XT_D2_BAND_TURNS", "0") == "1"      # tuck / track terms also while turning
D2_TURN_VX = tuple(float(v) for v in os.environ.get("XT_D2_TURN_VX", "0.3,4.5").split(","))   # kind-5 forward range
# d2f (d10_knee.txt: the rear knees ride the straight stop in plain STRAIGHT running at 4-5 m/s, wheel on the ground,
# 25-48 % of the time - not a turning problem): d_calf on every moving row except the held straight sprint, and
# (Codex 148) on the predicted angle q + D2_CALF_PRED * max(qdot, 0) so the approach is charged before the crossing
D2_CALF_ALL = os.environ.get("XT_D2_CALF_ALL", "0") == "1"
D2_CALF_PRED = float(os.environ.get("XT_D2_CALF_PRED", 0.0))
# d6a (28 Nov, Objective D.6, the team lead "Yes, go"; Codex 150 / 151; tools/d17_gait.txt: in turns commanded at 5-7 m/s the
# trot is kept but the loaded wheels slide sideways at 0.2-0.5 m/s (straight dash 0.06-0.11), and at wz 1 the inner
# rear wheel never lifts). On the D-cohort turn rows commanded >= D6_VX with |wz| >= 0.3, unloaded robot:
#   d_scrub  -W sum_wheels w_i min(max(|v_lat,i| - 0.08, 0) / 0.20, 3), w_i = clip(F_z,i / mg, 0, 1) on touching wheels,
#            v_lat = axle-site velocity along the base y axis (the dash's own 0.08 m/s is free)
#   d_dwell  -W mean_wheels clip((t_loaded,i - 0.40) / 0.20, 0, 1), t_loaded = time since the wheel was last unloaded
#            for >= 60 ms (3 policy steps)
#   d_guard  +W 0.5 [clip(sgn(c_wz) wz / |c_wz|, 0, 1) + clip(vx / c_vx, 0, 1)]  so turning less or slowing never pays
# all three weights default 0 (= d2g). Kind-6 commands come from XT_D2_HARD_VX / XT_D2_HARD_WZ (defaults = d2g).
D6_VX = float(os.environ.get("XT_D2_D6_VX", 5.0))
D6_W = {k: float(os.environ.get(f"XT_D2_W_{k.upper()}", 0.0)) for k in ("scrub", "dwell", "guard")}
D2_HARD_VX = tuple(float(v) for v in os.environ.get("XT_D2_HARD_VX", "5.5,7.0").split(","))
D2_HARD_WZ = tuple(float(v) for v in os.environ.get("XT_D2_HARD_WZ", "0.5,1.0").split(","))
# d6b (Codex 153): a second command mix for the rows that can earn the D.6 terms (flat tile, unloaded robot)
D2_MIX_FLAT = tuple(float(v) for v in os.environ.get("XT_D2_MIX_FLAT", "").split(",")) if os.environ.get("XT_D2_MIX_FLAT") else None
assert D2_MIX_FLAT is None or (len(D2_MIX_FLAT) == 6 and abs(sum(D2_MIX_FLAT) - 1.0) < 1e-6), D2_MIX_FLAT
D6_LAT_FREE, D6_LAT_SCALE, D6_DWELL_T, D6_DWELL_RAMP, D6_OFF_STEPS, D6_F_ON, D6_MG = 0.08, 0.20, 0.40, 0.20, 3, 1.0, 224.3
assert len(D2_MIX) == 6 and abs(sum(D2_MIX) - 1.0) < 1e-6, D2_MIX
# m2a (30 Nov; the team lead: "the braking curve should be included in this m2a only ... do it ... a good high speed which
# is ultra stable"; design with Codex 190 / 191). Every item is off at its default, so earlier runs are unchanged.
#   XT_M2_MIRROR  share of envs whose leg BRAKING limit is the motoring curve (brake_frac 0 = the organiser's "for the
#                 braking you can just flip the motoring curve"); drawn at every reset, the rest keep the plateau
#   XT_M2_LINE    share of envs whose DASH rows commanded above 5 m/s get the team eval's line hold as yaw command
#                 (gain 2, look-ahead 2 m, cap 1 rad/s, line = heading and position at the reset). Until now every fast
#                 row had yaw command exactly 0 in training while every dash of the evaluator runs with this hold.
#   XT_M2_PUSH    share of the envs the push event skips (env._xt_pure: rehearsal / exam / launch rows) that are pushed
#                 anyway (fixed random subset); on those the first push comes 3-7 s into the episode
#   XT_M2_W_GAP   -W clip((0.205 - d) / 0.033, 0, 1)^2 on rows commanded above 5, d = smaller same-side wheel-centre
#                 distance (the wheels touch at 0.172)
#   XT_M2_W_KNEE  -W sum over the four knees of clip((extension speed - 11) / 2, 0, 2)^2 on rows commanded above 5
#                 (flipped braking has no torque left against an extending knee from 12.2 rad/s)
#   XT_M2_W_REC   -W min(planar velocity error, 3 m/s) for XT_M2_REC_S seconds after a push on rows commanded above 5;
#                 the same rows leave the flat mask, so the trainer holds none of their outputs
M2 = {k: float(os.environ.get(f"XT_M2_{k.upper()}", v)) for k, v in
      (("mirror", 0.0), ("line", 0.0), ("push", 0.0), ("w_gap", 0.0), ("w_knee", 0.0), ("w_rec", 0.0), ("rec_s", 4.0))}
M2_ON = any(M2[k] > 0.0 for k in ("mirror", "line", "push", "w_gap", "w_knee", "w_rec"))


def _d2_cmd_cfg(base):
    """Command cfg: the parent's command (lanes + sprint cohort) with the D cohort on top."""
    from dataclasses import dataclass

    @dataclass(kw_only=True)
    class Arm21D2CommandCfg(type(base)):
        def build(self, env):
            cmd = super().build(env)
            cls = type(cmd)

            class Arm21D2Command(cls):
                def _update_command(self):
                    super()._update_command()
                    if M2["line"] <= 0.0:
                        return
                    from .phase4_arm15_env_cfg import line_hold_wz
                    e = self._env
                    st = e.__dict__.get("_xt_m2_line")
                    if st is None:                      # fixed random share of envs + the line of each env's episode
                        g = torch.Generator().manual_seed(4321)
                        st = e._xt_m2_line = {
                            "sel": (torch.rand(e.num_envs, generator=g) < M2["line"]).to(e.device),
                            "yaw": torch.zeros(e.num_envs, device=e.device),
                            "xy": torch.zeros(e.num_envs, 2, device=e.device),
                            "on": torch.zeros(e.num_envs, dtype=torch.bool, device=e.device),
                        }
                    data = self.robot.data
                    fresh = e.episode_length_buf <= 1
                    if bool(fresh.any()):
                        st["yaw"][fresh] = data.heading_w[fresh].to(st["yaw"].dtype)
                        st["xy"][fresh] = data.root_link_pos_w[fresh, :2].to(st["xy"].dtype)
                    c = self.vel_command_b
                    on = st["sel"] & self.is_dash_env & (c[:, 0] > 5.0) & (c[:, 1].abs() < 1e-3) & ~fresh
                    st["on"] = on
                    ids = on.nonzero(as_tuple=False).flatten()
                    if ids.numel():
                        dxy = data.root_link_pos_w[ids, :2].to(st["xy"].dtype) - st["xy"][ids]
                        ry = st["yaw"][ids]
                        dy = -torch.sin(ry) * dxy[:, 0] + torch.cos(ry) * dxy[:, 1]       # offset to the left of the line
                        wz = line_hold_wz(data.heading_w[ids].to(ry.dtype), dy, ry)
                        self.vel_command_b[ids, 2] = wz.to(c.dtype)

                def _resample_command(self, env_ids):
                    super()._resample_command(env_ids)
                    e = self._env
                    kind = getattr(self, "d2_kind", None)
                    if kind is None:
                        kind = self.d2_kind = torch.zeros(e.num_envs, dtype=torch.long, device=e.device)
                        self._d2_p = torch.tensor(D2_MIX, device=e.device)
                        self._d2_set = torch.zeros(e.num_envs, 3, device=e.device)     # what the cohort asked for
                    if env_ids.numel() == 0:
                        return
                    kind[env_ids] = 0
                    _, col = self.current_tiles()
                    base = ~self.is_dash_env[env_ids] & ~self.is_standing_env[env_ids]
                    sprint = getattr(self, "is_sprint_cohort", None)
                    if sprint is not None:
                        base &= ~sprint[env_ids]
                        if D2_SPRINT_SHORT > 0.0:                       # d2g: some sprints get a second command at speed
                            sp = env_ids[sprint[env_ids]]
                            sp = sp[torch.rand(sp.numel(), device=self.device) < D2_SPRINT_SHORT]
                            if sp.numel():
                                self.time_left[sp] = 3.5 + 2.0 * torch.rand(sp.numel(), device=self.device)
                    exam = getattr(e, "_xt_arm10_exam", None)           # Codex 146: speed-exam rows keep their goal
                    if exam is not None:
                        base &= ~exam[env_ids]
                    free = base & (col[env_ids] == self.flat_col)
                    p = torch.where(free, D2_FRAC, 0.0)
                    rough = torch.zeros_like(free)
                    if D2_FRAC_ROUGH > 0.0:
                        loaded = getattr(e, "_xt_loaded", None)
                        rough = base & (col[env_ids] == self.cfg.dash_terrains.index("random_rough"))
                        if loaded is not None:
                            rough &= ~loaded[env_ids]
                        p = torch.where(rough, D2_FRAC_ROUGH, p)
                    sel = torch.rand(env_ids.numel(), device=self.device) < p
                    ids = env_ids[sel]
                    n = ids.numel()
                    if n == 0:
                        return
                    dev = self.device
                    k = torch.multinomial(self._d2_p, n, replacement=True) + 1
                    if D2_MIX_FLAT is not None:                          # d6b: own mix on flat, unloaded rows
                        ld = getattr(e, "_xt_loaded", None)
                        clean = free[sel] if ld is None else (free[sel] & ~ld[ids])
                        kf = torch.multinomial(torch.tensor(D2_MIX_FLAT, device=dev), n, replacement=True) + 1
                        k = torch.where(clean, kf, k)
                    on_rough = rough[sel]                                # rough rows: no mid / hard-turn kinds, vx <= 4
                    k = torch.where(on_rough & (k == 4), torch.full_like(k, 3), k)
                    k = torch.where(on_rough & (k == 6), torch.full_like(k, 5), k)
                    if D2_STOP_FRAC > 0.0:                               # d2g: hard-stop practice from speed
                        v_now = e.scene["robot"].data.root_link_lin_vel_b[ids, 0]
                        stop = (v_now > D2_STOP_VX) & ~on_rough & (torch.rand(n, device=dev) < D2_STOP_FRAC)
                        r3 = torch.rand(n, device=dev)
                        ks = torch.where(r3 < 0.4, torch.full_like(k, 1),
                                         torch.where(r3 < 0.6, torch.full_like(k, 2), torch.full_like(k, 7)))
                        k = torch.where(stop, ks, k)
                        c2 = e.__dict__.setdefault("_xt_d2_stop_n", torch.zeros(2, device=e.device))
                        c2 += torch.stack((torch.tensor(float(n), device=e.device), stop.float().sum()))
                    u, u2 = torch.rand(n, device=dev), torch.rand(n, device=dev)
                    sg = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
                    vx = torch.zeros(n, device=dev)
                    wz = torch.zeros(n, device=dev)
                    vx = torch.where(k == 1, -(0.2 + 0.8 * u), vx)
                    vx = torch.where(k == 2, 0.2 + 1.0 * u, vx)
                    vx = torch.where(k == 3, 1.2 + 2.8 * u, vx)
                    vx = torch.where(k == 4, 4.0 + 1.4 * u, vx)
                    t_lo, t_hi = D2_TURN_VX
                    vx = torch.where(k == 5, t_lo + torch.where(on_rough, max(min(t_hi, 4.0) - t_lo, 0.0), t_hi - t_lo) * u, vx)
                    wz = torch.where(k == 5, sg * (0.4 + 0.6 * u2), wz)
                    vx = torch.where(k == 6, D2_HARD_VX[0] + (D2_HARD_VX[1] - D2_HARD_VX[0]) * u, vx)
                    wz = torch.where(k == 6, sg * (D2_HARD_WZ[0] + (D2_HARD_WZ[1] - D2_HARD_WZ[0]) * u2), wz)
                    vy = torch.zeros(n, device=dev)
                    if D2_LAT > 0.0:
                        # m13 (1 Dec): pure SIDEWAYS rows. Nothing in this task ever commanded vy on a flat tile (the
                        # line above wrote 0), so a lateral teacher had no rows to label. A share D2_LAT of the cohort
                        # rows on flat tiles gets (0, +-U(D2_LAT_V), 0); they count as kind 2 (low speed), so d_track
                        # holds the forward speed at its command, 0.
                        lat = ~on_rough & (torch.rand(n, device=dev) < D2_LAT)
                        vy = torch.where(lat, sg * (D2_LAT_V[0] + (D2_LAT_V[1] - D2_LAT_V[0]) * u2), vy)
                        vx = torch.where(lat, torch.zeros_like(vx), vx)
                        wz = torch.where(lat, torch.zeros_like(wz), wz)
                        k = torch.where(lat, torch.full_like(k, 2), k)
                    if D2_VEC > 0.0:
                        # m14 (1 Dec): COMBINED rows for the vector teacher: a forward speed U(D2_VEC_VX) together with
                        # yaw (40 %: |wz| 0.2-1.0), with sideways (35 %: |vy| 0.15-1.0) or with both (25 %: |vy| 0.15-0.5,
                        # |wz| 0.2-0.65), signs independent. Flat, unloaded cohort rows only, never a pure-sideways row.
                        # Kinds: with yaw 5 (vx <= 4.5) or 6; without yaw the straight kind of that speed (2 / 3 / 4).
                        vec = ~on_rough & (torch.rand(n, device=dev) < D2_VEC / max(1.0 - D2_LAT, 1e-6))
                        if D2_LAT > 0.0:
                            vec &= ~lat
                        ldv = getattr(e, "_xt_loaded", None)
                        if ldv is not None:
                            vec &= ~ldv[ids]
                        u3, u4, u5, r5 = (torch.rand(n, device=dev) for _ in range(4))
                        sg2 = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
                        vxv = D2_VEC_VX[0] + (D2_VEC_VX[1] - D2_VEC_VX[0]) * u3
                        both = r5 >= 0.75
                        wzv = torch.where((r5 < 0.40) | both, sg * (0.2 + torch.where(both, 0.45, 0.8) * u4), torch.zeros_like(u4))
                        vyv = torch.where(r5 >= 0.40, sg2 * (0.15 + torch.where(both, 0.35, 0.85) * u5), torch.zeros_like(u5))
                        kv = torch.where(wzv.abs() > 0.0, torch.where(vxv <= 4.5, torch.full_like(k, 5), torch.full_like(k, 6)),
                                         torch.where(vxv < 1.2, torch.full_like(k, 2), torch.where(vxv < 4.0, torch.full_like(k, 3), torch.full_like(k, 4))))
                        vx = torch.where(vec, vxv, vx)
                        vy = torch.where(vec, vyv, vy)
                        wz = torch.where(vec, wzv, wz)
                        k = torch.where(vec, kv, k)
                        cv = e.__dict__.setdefault("_xt_d2_vec_n", torch.zeros(2, device=e.device))
                        cv += torch.stack((torch.tensor(float(n), device=e.device), vec.float().sum()))
                    if D2_TOP > 0.0:
                        # m14 (1 Dec): straight TOP-BAND rows U(D2_TOP_VX) for the top-command map (asked 6.0-6.5 is
                        # relabelled as 6.0-7.0): the cohort's own straight kinds stop at 5.4. Flat rows, kind 4.
                        top = ~on_rough & (vy.abs() < 1e-6) & (wz.abs() < 1e-6) & (torch.rand(n, device=dev) < D2_TOP)
                        vx = torch.where(top, D2_TOP_VX[0] + (D2_TOP_VX[1] - D2_TOP_VX[0]) * torch.rand(n, device=dev), vx)
                        k = torch.where(top, torch.full_like(k, 4), k)
                    self.vel_command_b[ids, 0] = vx.to(self.vel_command_b.dtype)
                    self.vel_command_b[ids, 1] = vy.to(self.vel_command_b.dtype)
                    self.vel_command_b[ids, 2] = wz.to(self.vel_command_b.dtype)
                    self.vel_command_w[ids] = self.vel_command_b[ids]
                    self.is_heading_env[ids] = False
                    self.is_world_env[ids] = False
                    for flag in ("is_atcap_env", "is_sprint_env"):
                        f = getattr(self, flag, None)
                        if f is not None:
                            f[ids] = False
                    stand = getattr(e, "_xt_a20a_stand", None)          # Codex 145: no stale dash-stand timer on D rows
                    if stand is not None:
                        stand[ids] = 0.0
                    self.time_left[ids] = D2_HOLD[0] + torch.rand(n, device=dev) * (D2_HOLD[1] - D2_HOLD[0])
                    kind[ids] = k
                    self._d2_set[ids] = self.vel_command_b[ids, :3].float()
                    cnt = e.__dict__.setdefault("_xt_d2_n", torch.zeros(8, device=e.device))
                    cnt[0] += float(env_ids.numel())
                    cnt[1] += float(free.sum())
                    cnt[2:8] += torch.bincount((k - 1).clamp(max=5), minlength=6)[:6].float()   # kind 7 counted with 6

            cmd.__class__ = Arm21D2Command
            return cmd

    return Arm21D2CommandCfg


class _D2State:
    def __init__(self, env):
        robot = env.scene["robot"]
        self.step = -1
        self.out = {}
        self.calf = robot.find_joints([f"{l}_calf_joint" for l in ("FL", "FR", "RL", "RR")], preserve_order=True)[0]
        self.sites = [robot.site_names.index(s) for s in ("FL_axle", "FR_axle")]
        self.sites4 = [robot.site_names.index(s) for s in ("FL_axle", "FR_axle", "RL_axle", "RR_axle")]   # sensor order
        self.t_load = torch.zeros(env.num_envs, 4, device=env.device)
        self.off = torch.zeros(env.num_envs, 4, dtype=torch.long, device=env.device)


def _d2_stat(env, key, mask, value):
    s = env.__dict__.setdefault("_xt_d2_sum", {})
    a = s.get(key)
    if a is None:
        a = s[key] = torch.zeros(2, device=value.device)
    a += torch.stack((mask.sum().float(), torch.where(mask, value, torch.zeros_like(value)).sum()))


def _d2_update(env):
    """Once per env step: every D2 cost / reward, the masks and the logged statistics."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    from .phase4_arm20g_env_cfg import _flat_tile, _loaded, _locomoting, _spacing, track_cost
    st = getattr(env, "_xt_d2", None)
    if st is None:
        st = env._xt_d2 = _D2State(env)
    if st.step == env.common_step_counter:
        return st.out
    st.step = env.common_step_counter
    n, dev = env.num_envs, env.device
    tw = env.command_manager.get_term("twist")
    cmd = tw.command
    data = env.scene["robot"].data
    vx, wz = data.root_link_lin_vel_b[:, 0], data.root_link_ang_vel_b[:, 2]
    kind = getattr(tw, "d2_kind", None)
    if kind is None:
        kind = torch.zeros(n, dtype=torch.long, device=dev)
    live = env.episode_length_buf > 1
    zero = torch.zeros(n, device=dev)
    c, cw = cmd[:, 0], cmd[:, 2]
    straight = live & (((kind >= 1) & (kind <= 4)) | (kind == 7))
    turn = live & (kind >= 5) & (kind <= 6)
    cref = c                                                  # d2g: speed reference that comes down at D2_RAMP_DEC
    ramping = torch.zeros(n, dtype=torch.bool, device=dev)
    if D2_RAMP_DEC > 0.0:
        ref = getattr(st, "ref", None)
        if ref is None:
            ref = vx.clone()
        new_cmd = ~live | (tw.time_since_resample <= 1.5 * env.step_dt)
        ref = torch.where(new_cmd, vx, ref)                   # a new command starts the ramp from the speed it finds
        slowing = (ref.abs() > c.abs() + 1e-6) | (ref * c < 0.0)
        lim = D2_RAMP_DEC * env.step_dt
        ref = torch.where(slowing, ref + (c - ref).clamp(-lim, lim), c)
        st.ref = ref
        cref = ref
        ramping = straight & ((cref - c).abs() > 0.05)
    brake = torch.where(ramping, ((cref.abs() - vx.abs() - 0.15) / 0.25).clamp(0.0, 3.0).square(), zero)
    pitch_deg = torch.rad2deg(torch.asin(data.projected_gravity_b[:, 0].clamp(-1.0, 1.0)))     # + = nose down
    slowing_row = live & ((vx.abs() - c.abs()) > 1.0)
    pitchc = torch.where(slowing_row, ((pitch_deg - 8.0) / 8.0).clamp(0.0, 3.0).square(), zero)
    _d2_stat(env, "ramp_share", torch.ones(n, dtype=torch.bool, device=dev), ramping.float())
    _d2_stat(env, "ramp_ahead_mps", ramping, (cref.abs() - vx.abs()).clamp(min=0.0))
    _d2_stat(env, "slowing_share", torch.ones(n, dtype=torch.bool, device=dev), slowing_row.float())
    _d2_stat(env, "slowing_pitch_deg", slowing_row, pitch_deg)
    _d2_stat(env, "slowing_pitch_over15_share", slowing_row, (pitch_deg > 15.0).float())
    track = torch.exp(-((vx - cref) / D2_SIG).square())
    zo = ((torch.sign(c) * (vx - cref) - D2_FREE) / D2_SIG).clamp(min=0.0)
    over_mult = straight.float()
    if D2_OVER_WIDE:
        over = torch.where(zo > 1.0, 2.0 * zo - 1.0, zo.square()).clamp(max=8.0)
        lag = getattr(env, "_xt_b1_lag", None)
        exam = getattr(env, "_xt_arm10_exam", None)
        if lag is not None:
            wide = (live & ~tw.is_dash_env & ~tw.is_standing_env & ~_loaded(env) & (cmd[:, 1].abs() < 0.05) & (cw.abs() < 0.1)
                    & (c >= D2_OVER_BAND[0]) & (c <= D2_OVER_BAND[1]) & (lag > 0) & (tw.time_since_resample >= 1.0))
            if exam is not None:
                wide &= ~exam
            lm = torch.where(lag >= 6, 2.0, torch.where(lag >= 4, 1.5, 1.0))
            over_mult = torch.maximum(over_mult, torch.where(wide, lm, torch.zeros_like(lm)))
            _d2_stat(env, "over_wide_share", torch.ones(n, dtype=torch.bool, device=dev), wide.float())
            _d2_stat(env, "over_wide_excess_mps", wide, (torch.sign(c) * (vx - c)).clamp(min=0.0))
            for v in (2, 4, 6):
                _d2_stat(env, f"over_wide_cost_lag{v}", wide & (lag == v), over)
    else:
        over = zo.square().clamp(max=1.0)
    yaw = torch.exp(-((wz - cw) / D2_SIG).square()) * torch.where(kind == 6, 2.0, 1.0)
    q = data.joint_pos[:, st.calf]
    qe = q + D2_CALF_PRED * data.joint_vel[:, st.calf].clamp(min=0.0) if D2_CALF_PRED > 0.0 else q
    calf = (((D2_CALF_M - (D2_CALF_STRAIGHT - qe)) / D2_CALF_M).clamp(0.0, 2.0).square()
            + ((D2_CALF_M - (q - D2_CALF_FOLD)) / D2_CALF_M).clamp(0.0, 2.0).square()).sum(dim=1)
    turning = _locomoting(env) & (cw.abs() > 0.2)
    calf_on = turning
    if D2_CALF_ALL:
        held_sprint = (c >= 5.5) & (cmd[:, 1].abs() < 0.05) & (cw.abs() < 0.1)
        calf_on = _locomoting(env) & ~held_sprint
    mid = _locomoting(env) & _flat_tile(env) & (cmd[:, 1].abs() < 0.05) & (cw.abs() < 0.1) & (c >= 3.5) & (c <= 5.0)
    mmid = (D2_CALF_STRAIGHT - q).min(dim=1).values
    _d2_stat(env, "midstraight_calf_past_stop_share", mid, (mmid < 0.0).float())
    _d2_stat(env, "midstraight_calf_margin_min_deg", mid, torch.rad2deg(mmid))
    _d2_stat(env, "calf_on_share", torch.ones(n, dtype=torch.bool, device=dev), calf_on.float())
    pos = data.site_pos_w[:, st.sites]
    qq = data.root_link_quat_w[:, None, :].expand(n, 2, 4).reshape(-1, 4)
    xb = quat_apply_inverse(qq, (pos - data.root_link_pos_w[:, None, :]).reshape(-1, 3)).view(n, 2, 3)[..., 0]
    tuck = (((D2_X_NOM - D2_X_BACK) - xb) / D2_X_SCALE).clamp(0.0, 2.0).square().sum(dim=1)
    _, (_, tr) = _spacing(env)
    band = (_locomoting(env) & _flat_tile(env) & ~_loaded(env) & (cmd[:, 1].abs() < 0.1)
            & (c >= D2_BAND[0]) & (c <= D2_BAND[1]))
    if not D2_BAND_TURNS:
        band &= cw.abs() < 0.2
    four = band & (c >= 3.5) & (c <= 4.5) & (cw.abs() < 0.2)              # the two things d2e is judged on
    fast_turn = turning & (c >= 3.5)
    margin = (D2_CALF_STRAIGHT - q).min(dim=1).values
    _d2_stat(env, "tuck4_front_axle_behind_nominal_mm", four, 1000.0 * (D2_X_NOM - xb.mean(dim=1)))
    _d2_stat(env, "fastturn_calf_margin_min_deg", fast_turn, torch.rad2deg(margin))
    _d2_stat(env, "fastturn_calf_past_stop_share", fast_turn, (margin < 0.0).float())
    _d2_stat(env, "fastturn_share", torch.ones(n, dtype=torch.bool, device=dev), fast_turn.float())
    lin = (1.0 - (vx - cref).abs() / c.abs().clamp_min(0.5)).clamp(0.0, 1.0)   # d2b: gradient far from the command too
    # ---- D.6 (d6a): stride turns at speed - sideways sliding of loaded wheels, wheels that never unload, guard ----
    sensor = env.scene["wheels_ground_contact"]                                    # FL, FR, RL, RR
    fz4 = sensor.data.force.view(n, -1, 3)[:, :, 2].abs()
    touched = torch.max(torch.norm(sensor.data.force_history, dim=-1), dim=-1)[0] > D6_F_ON
    st.off.copy_(torch.where(touched, torch.zeros_like(st.off), st.off + 1))
    lifted = st.off == D6_OFF_STEPS                                               # the step a real lift is confirmed
    st.t_load.copy_(torch.where(st.off >= D6_OFF_STEPS, torch.zeros_like(st.t_load), st.t_load + env.step_dt))
    st.t_load.masked_fill_(~live[:, None], 0.0)
    st.off.masked_fill_(~live[:, None], 0)
    dwell = ((st.t_load - D6_DWELL_T) / D6_DWELL_RAMP).clamp(0.0, 1.0).mean(dim=1)
    q4 = data.root_link_quat_w[:, None, :].expand(n, 4, 4).reshape(-1, 4)
    lat = quat_apply_inverse(q4, data.site_lin_vel_w[:, st.sites4].reshape(-1, 3)).view(n, 4, 3)[..., 1].abs()
    wl = (fz4 / D6_MG).clamp(0.0, 1.0) * touched.float()
    scrub = (wl * ((lat - D6_LAT_FREE).clamp(min=0.0) / D6_LAT_SCALE).clamp(max=3.0)).sum(dim=1)
    guard = 0.5 * ((torch.sign(cw) * wz / cw.abs().clamp_min(0.1)).clamp(0.0, 1.0) + (vx / c.clamp_min(0.5)).clamp(0.0, 1.0))
    d6 = live & (kind >= 5) & (kind <= 6) & (c >= D6_VX) & (cw.abs() >= 0.3) & ~_loaded(env)
    sprint_row = _locomoting(env) & _flat_tile(env) & (c >= 5.5) & (cmd[:, 1].abs() < 0.05) & (cw.abs() < 0.1)
    scrub_mps = (touched.float() * lat).sum(dim=1) / touched.float().sum(dim=1).clamp_min(1.0)
    for name, m6 in (("d6", d6), ("sprint", sprint_row)):                         # the sprint rows are the reference
        _d2_stat(env, f"{name}_scrub_mps", m6, scrub_mps)
        _d2_stat(env, f"{name}_scrub_cost", m6, scrub)
        _d2_stat(env, f"{name}_dwell_cost", m6, dwell)
        _d2_stat(env, f"{name}_lifts_per_s_wheel", m6, lifted.float().sum(dim=1) / (4.0 * env.step_dt))
        _d2_stat(env, f"{name}_wheel_over_0p4s_share", m6, (st.t_load > D6_DWELL_T).float().mean(dim=1))
    _d2_stat(env, "d6_share", torch.ones(n, dtype=torch.bool, device=dev), d6.float())
    _d2_stat(env, "d6_wz_over_cmd", d6, wz / torch.where(cw.abs() > 0.1, cw, torch.ones_like(cw)))
    _d2_stat(env, "d6_vx_over_cmd", d6, vx / c.clamp_min(0.1))
    _d2_stat(env, "d6_vx_mps", d6, vx)
    _d2_stat(env, "d6_guard", d6, guard)
    st.out = {"track": torch.where(straight, track, zero), "over": over_mult * over, "brake": brake, "pitch": pitchc,
              "scrub": torch.where(d6, scrub, zero), "dwell": torch.where(d6, dwell, zero),
              "guard": torch.where(d6, guard, zero),
              "lin": torch.where(straight, lin, zero),
              "yaw": torch.where(turn, yaw, zero), "calf": torch.where(calf_on, calf, zero),
              "tuckx": torch.where(band, tuck, zero), "trackw": torch.where(band, track_cost(tr), zero)}
    for k in range(1, 7):
        m = live & (kind == k)
        if k <= 4:
            _d2_stat(env, f"k{k}_vx_over_cmd", m & (c.abs() > 0.1), vx / torch.where(c.abs() > 0.1, c, torch.ones_like(c)))
            _d2_stat(env, f"k{k}_abs_err", m, (vx - c).abs())
        else:
            _d2_stat(env, f"k{k}_wz_over_cmd", m, wz / torch.where(cw.abs() > 0.1, cw, torch.ones_like(cw)))
            _d2_stat(env, f"k{k}_vx_over_cmd", m, vx / c.clamp_min(0.1))
    _d2_stat(env, "cohort_share", torch.ones(n, dtype=torch.bool, device=dev), (kind > 0).float())
    _d2_stat(env, "over_cost", straight, over)
    _d2_stat(env, "calf_cost_turning", turning, calf)
    _d2_stat(env, "calf_margin_straight_min_rad", turning, (D2_CALF_STRAIGHT - q).min(dim=1).values)
    _d2_stat(env, "band_front_axle_x_mm", band, 1000.0 * xb.mean(dim=1))
    _d2_stat(env, "band_track_front_mm", band, 1000.0 * tr[:, 0])
    _d2_stat(env, "band_track_rear_mm", band, 1000.0 * tr[:, 1])
    _d2_stat(env, "band_tuck_cost", band, tuck)
    _d2_stat(env, "band_share", torch.ones(n, dtype=torch.bool, device=dev), band.float())
    want = getattr(tw, "_d2_set", None)                 # Codex 145: sampled and emitted commands must agree
    if want is not None:
        _d2_stat(env, "cmd_mismatch_twist", kind > 0, (cmd[:, :3] - want).abs().sum(dim=1))
        try:
            tgt = env.command_manager.get_command("twist_target")
            _d2_stat(env, "cmd_mismatch_twist_target", kind > 0, (tgt[:, :3] - want).abs().sum(dim=1))
        except Exception:                                # noqa: BLE001  (no such term in this env)
            pass
    return st.out


def _d2_term(key):
    def f(env):
        return _d2_update(env)[key]
    f.__name__ = f"d2_{key}"
    return f


# ---- Objective E1 (28 Nov, the team lead's overnight brief; Codex 155 / 156): motor-limit BUDGET + sprint speed ----
# the team lead's rule: requested torque >= 95 % of the torque-speed limit for at most 35 % of the time per motor, >= 98.5 %
# essentially never, wheels <= 40 rad/s. Per PHYSICS substep (hook on env.sim.step, same envelope as _tq_usage: legs =
# the judge's dyno law, wheels = the DC line) each motor's requested / available torque u is compared with 0.95 and
# 0.985; per policy step c95, c985 [n, 16] = share of that step's substeps above the threshold.
#   e_lim   -sum_motors (lam95_j c95_j + lam985_j c985_j) on flat, unloaded, straight rows commanded >= XT_D2_E_VMIN
#   duals   once per rollout (48 env steps): lam <- clip(lam + eta (share_j - budget), 0, max), share_j = the motor's
#           mean share over the rollout, taken as the larger of two strata (commands VMIN-5.5 and >= 5.5)
#   e_over  -W max over the step's substeps of clip((|w_wheel| - 40) / 2, 0, 1), mean over wheels (same rows)
#   e_speed +W min(vx, c) / c on the straight sprint rows (c >= 5.5)
#   e_fa    -W clip((FA_MIN - min same-side fore-aft spacing) / 0.03, 0, 2)^2,  e_trk -W clip((TRK_MIN - min track) / 0.02, 0, 2)^2
#           on the sprint rows (floors = the base's dash values, so the stance cannot close while the sprint is open)
E_ON = os.environ.get("XT_D2_E_ON", "0") == "1"
E = {k: float(os.environ.get(f"XT_D2_E_{k.upper()}", v)) for k, v in (
    ("b95", 0.30), ("b985", 0.005), ("eta95", 0.05), ("eta985", 0.1), ("max95", 1.5), ("max985", 3.0),
    ("leg0", 0.05), ("wheel0", 0.1), ("l985", 0.05), ("w_over", 2.0), ("wcap", 40.0), ("vmin", 3.0), ("start", 480.0),
    ("w_speed", 0.0), ("w_fa", 0.0), ("fa_min", 0.282), ("w_trk", 0.0), ("trk_min", 0.333), ("every", 48.0))}


class _EState:
    def __init__(self, env):
        base = getattr(env, "_xt_tq", None) or _TQState(env)
        env._xt_tq = base
        n, d = env.num_envs, env.device
        self.base = base
        self.n95 = torch.zeros(n, 16, device=d)
        self.n985 = torch.zeros(n, 16, device=d)
        self.wov = torch.zeros(n, 4, device=d)
        self.nsub = 0
        self.lam95 = torch.where(base.wheel, torch.full((16,), E["wheel0"], device=d), torch.full((16,), E["leg0"], device=d))
        self.lam985 = torch.full((16,), E["l985"], device=d)
        self.acc = torch.zeros(2, 2, 16, device=d)             # stratum x threshold x motor
        self.cnt = torch.zeros(2, device=d)
        self.share = torch.zeros(2, 16, device=d)              # threshold x motor, last rollout
        self.last = 0
        self.step = -1
        self.out = None
        self.ring_q = torch.zeros(8, n, 16, device=d)
        self.ring_w = torch.zeros(8, n, 16, device=d)
        self.ptr = 0
        self.tau_req = torch.zeros(n, 16, device=d)
        self.nsub_seen = 0


def _e_usage(base, q, w, qt, wt):
    """Requested / available torque u [n, 16] for given targets (same envelope as _tq_usage), tau, w."""
    from xterra_loco.mjlab.actuator.measured_leg import measured_leg_limits
    tau = base.kp * (qt - q) + base.kd * (wt - w)
    one = torch.ones_like(w)
    lo_l, hi_l = measured_leg_limits(w, base.gear * one, one, one, 0.0 * one, one)
    wc = w.clamp(-90.0, 90.0)
    hi = torch.where(base.wheel, torch.clamp(14.0 * (1.0 - wc / 45.0), max=14.0), hi_l)
    lo = torch.where(base.wheel, torch.clamp(14.0 * (-1.0 - wc / 45.0), min=-14.0), lo_l)
    u_pos = torch.where(hi > 1e-6, tau / hi.clamp(min=1e-6), torch.where(tau > 1e-6, 2.0 * one, 0.0 * one))
    u_neg = torch.where(lo < -1e-6, tau / lo.clamp(max=-1e-6), torch.where(tau < -1e-6, 2.0 * one, 0.0 * one))
    return torch.where(tau >= 0.0, u_pos, u_neg), tau, w


def _e_install(env):
    st = getattr(env, "_xt_e", None)
    if st is not None:
        return st
    st = env._xt_e = _EState(env)
    orig = env.sim.step

    def step(*a, **k):
        # Codex 157: the actuators apply the B1 action delay (lag in physics steps) INSIDE their delay buffers, so
        # the request that reaches the motor uses the target written `lag` substeps ago. Keep the last 8 substeps of
        # the target buffers and evaluate the request with each env's own lagged target.
        data = env.scene["robot"].data
        ids = st.base.ids
        st.ring_q[st.ptr] = data.joint_pos_target[:, ids]
        st.ring_w[st.ptr] = data.joint_vel_target[:, ids]
        lag = getattr(env, "_xt_b1_lag", None)
        if lag is None:
            qt, wt = st.ring_q[st.ptr], st.ring_w[st.ptr]
        else:
            sel = (st.ptr - lag.clamp(0, 7)) % 8
            ar = torch.arange(env.num_envs, device=env.device)
            qt, wt = st.ring_q[sel, ar], st.ring_w[sel, ar]
        st.ptr = (st.ptr + 1) % 8
        u, tau, w = _e_usage(st.base, data.joint_pos[:, ids], data.joint_vel[:, ids], qt, wt)
        st.tau_req = tau
        st.n95 += (u >= 0.95).float()
        st.n985 += (u >= 0.985).float()
        st.wov = torch.maximum(st.wov, ((w[:, st.base.wheel].abs() - E["wcap"]) / 2.0).clamp(0.0, 1.0))
        st.nsub += 1
        return orig(*a, **k)
    env.sim.step = step
    return st


def _e_update(env):
    from .phase4_arm20g_env_cfg import _flat_tile, _loaded, _locomoting, _spacing
    st = _e_install(env)
    if st.step == env.common_step_counter:
        return st.out
    st.step = env.common_step_counter
    n, dev = env.num_envs, env.device
    k = float(max(st.nsub, 1))
    c95, c985 = st.n95 / k, st.n985 / k
    cmd = env.command_manager.get_term("twist").command
    c = cmd[:, 0]
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    clean = (_locomoting(env) & (env.episode_length_buf > 1) & _flat_tile(env) & ~_loaded(env)
             & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.1))
    mid = clean & (c >= E["vmin"]) & (c < 5.5)
    sprint = clean & (c >= 5.5)
    rows = mid | sprint
    lim = (c95 * st.lam95).sum(dim=1) + (c985 * st.lam985).sum(dim=1)
    over = st.wov.mean(dim=1)
    for i, m in enumerate((mid, sprint)):
        if bool(m.any()):
            st.acc[i, 0] += c95[m].sum(dim=0)
            st.acc[i, 1] += c985[m].sum(dim=0)
            st.cnt[i] += m.sum()
    st.nsub_seen = st.nsub
    if env.common_step_counter - st.last >= int(E["every"]):
        st.last = env.common_step_counter
        sh = (st.acc / st.cnt.clamp_min(1.0)[:, None, None]).max(dim=0).values       # threshold x motor
        if getattr(st, "t0", None) is None:
            st.t0 = env.common_step_counter                      # the counter is restored on resume: count from here
        if env.common_step_counter - st.t0 >= int(E["start"]):   # Codex 157: no dual wind-up while the actor is frozen
            st.lam95 = (st.lam95 + E["eta95"] * (sh[0] - E["b95"])).clamp(0.0, E["max95"])
            st.lam985 = (st.lam985 + E["eta985"] * (sh[1] - E["b985"])).clamp(0.0, E["max985"])
        st.share = sh.clone()
        st.acc.zero_()
        st.cnt.zero_()
    fa, tr = _spacing(env)[1]
    fa_c = ((E["fa_min"] - fa.min(dim=1).values) / 0.03).clamp(0.0, 2.0).square()
    trk_c = ((E["trk_min"] - tr.min(dim=1).values) / 0.02).clamp(0.0, 2.0).square()
    speed = (vx.clamp(min=0.0) / c.clamp_min(1.0)).clamp(max=1.0)
    zero = torch.zeros(n, device=dev)
    st.out = {"lim": torch.where(rows, lim, zero), "over": torch.where(rows, over, zero),
              "speed": torch.where(sprint, speed, zero), "fa": torch.where(sprint, fa_c, zero),
              "trk": torch.where(sprint, trk_c, zero)}
    allm = torch.ones(n, dtype=torch.bool, device=dev)
    for g, name in enumerate(_TQ_GROUPS):
        sel = st.base.grp == g
        _d2_stat(env, f"e_share95_{name}", allm, st.share[0][sel].max().expand(n))
        _d2_stat(env, f"e_share985_{name}", allm, st.share[1][sel].max().expand(n))
        _d2_stat(env, f"e_lam95_{name}", allm, st.lam95[sel].max().expand(n))
        _d2_stat(env, f"e_lam985_{name}", allm, st.lam985[sel].max().expand(n))
        _d2_stat(env, f"e_sprint_c95_{name}", sprint, c95[:, sel].mean(dim=1))
    # parity (Codex 157): the motor torque the simulator applied vs my reconstructed request, on rows where every
    # motor asked for less than 80 % of its limit in the whole step (so nothing was clipped): mean |difference| N m,
    # per action delay. -1 = the applied torque is not exposed by this robot data object.
    applied = None
    robot = env.scene["robot"]
    for nm in ("actuator_force", "applied_torque", "joint_torque", "joint_effort"):
        v = getattr(robot.data, nm, None)
        if torch.is_tensor(v) and v.dim() == 2 and v.shape[1] >= 16:
            if getattr(st, "amap", None) is None:                # column order of the applied-torque array
                names = list(getattr(robot, "actuator_names", None) or robot.joint_names)
                want = [robot.joint_names[i] for i in st.base.ids]
                key = lambda s: s.replace("_actuator", "").replace("_joint", "")  # noqa: E731
                idx = {key(x): k for k, x in enumerate(names)}
                st.amap = [idx.get(key(x), -1) for x in want]
                print(f"[E1] applied torque = data.{nm} {tuple(v.shape)}; columns {names[:16]}; map {st.amap}", flush=True)
            if min(st.amap) >= 0 and max(st.amap) < v.shape[1]:
                applied = v[:, st.amap]
            break
    quiet = rows & (c95.sum(dim=1) == 0.0)
    lagv = getattr(env, "_xt_b1_lag", None)
    if applied is None:
        _d2_stat(env, "e_parity_nm", allm, -torch.ones(n, device=dev))
    else:
        err = (applied - st.tau_req).abs().mean(dim=1)
        for lv in (0, 6):
            _d2_stat(env, f"e_parity_nm_lag{lv}", quiet if lagv is None else quiet & (lagv == lv), err)
    _d2_stat(env, "e_substeps_per_step", allm, torch.full((n,), float(st.nsub_seen), device=dev))
    _d2_stat(env, "e_sprint_vx", sprint, vx)
    _d2_stat(env, "e_sprint_share", allm, sprint.float())
    _d2_stat(env, "e_mid_share", allm, mid.float())
    _d2_stat(env, "e_sprint_wheel_over", sprint, over)
    _d2_stat(env, "e_sprint_fa_min_mm", sprint, 1000.0 * fa.min(dim=1).values)
    _d2_stat(env, "e_sprint_track_min_mm", sprint, 1000.0 * tr.min(dim=1).values)
    st.n95.zero_()
    st.n985.zero_()
    st.wov.zero_()
    st.nsub = 0
    return st.out


def _e_term(key):
    def f(env):
        return _e_update(env)[key]
    f.__name__ = f"e_{key}"
    return f


# e5 (28 Nov): the leg trims of the wrapper teacher are applied by COMMAND, so the wrapped policy and its student also
# carry them over obstacles and with payloads, where the battery got worse (tools/d12_w_f3c3r8c10.txt: obstacles
# 14-15 / 18 vs 16-18, self-collisions). XT_D2_E_FLAT=1 publishes extras["e_flat_mask"] = flat tile and unloaded robot;
# TrackBCPPO records it per transition (EstimatorPPO's masked-anchor recorder) and applies the trims only there, so on
# rough / loaded sprint rows the hold target stays the unshifted parent.
E_FLAT = os.environ.get("XT_D2_E_FLAT", "0") == "1"


# ---------------------------------------------------- m2a ----------------------------------------------------
def _m2_leg_law(env, env_ids, **kw):
    """measured_leg_law, then brake_frac 0 (braking limit = motoring curve) on a share XT_M2_MIRROR of the reset envs."""
    from xterra_loco.mjlab.actuator.measured_leg import MeasuredLegActuator, measured_leg_law
    measured_leg_law(env, env_ids, **kw)
    if M2["mirror"] <= 0.0:
        return
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids.to(env.device, dtype=torch.long)
    if ids.numel() == 0:
        return
    flag = env.__dict__.get("_xt_m2_flip")
    if flag is None:
        flag = env._xt_m2_flip = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    flip = torch.rand(ids.numel(), device=env.device) < M2["mirror"]
    flag[ids] = flip
    sel = ids[flip]
    if sel.numel():
        n_act = 0
        for a in env.scene["robot"].actuators:
            if isinstance(a, MeasuredLegActuator):
                a.brake_frac[sel] = 0.0
                n_act += 1
        assert n_act > 0, "m2a: no measured leg actuator found for the flipped braking law"
    if not env.__dict__.get("_xt_m2_law_said"):
        env._xt_m2_law_said = True
        from xterra_loco.mjlab.actuator.measured_leg import measured_leg_limits
        one = torch.ones(1, device=env.device)
        out = []
        for name, gear, v in (("thigh", 1.0, 20.0), ("thigh", 1.0, 25.0), ("knee", 2.0, 8.0), ("knee", 2.0, 13.0)):
            lo_p, _ = measured_leg_limits(v * one, gear * one, one, one, 0.0 * one, 1.0 * one)
            lo_f, _ = measured_leg_limits(v * one, gear * one, one, one, 0.0 * one, 0.0 * one)
            out.append(f"{name} at {v:g} rad/s: plateau {float(-lo_p):.2f} / flipped {float(-lo_f):.2f} N m")
        print(f"[INFO] m2a braking limit against the motion (joint side): {'; '.join(out)}; flipped on "
              f"{int(flip.sum())} of {ids.numel()} envs of this reset (share asked {M2['mirror']:.2f})", flush=True)


from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import horizontal_push_impulse as _M2HPI  # noqa: E402


class _M2Push(_M2HPI):
    """The push event, plus: a fixed random share XT_M2_PUSH of the excluded (pure) envs is pushed too, first push 3-7 s
    into their episode; env._xt_m2_tpush = seconds since the last push started on each env (large after a reset)."""

    def __call__(self, env, env_ids, **kw):
        n, dev = env.num_envs, self._active.device
        t = env.__dict__.get("_xt_m2_tpush")
        if t is None:
            t = env._xt_m2_tpush = torch.full((n,), 1.0e6, device=env.device)
            g = torch.Generator().manual_seed(1234)
            self._m2_keep = (torch.rand(n, generator=g) < M2["push"]).to(dev)
        fresh = (env.episode_length_buf <= 1).to(dev)
        attr = kw.get("exclude_attr")
        pure = getattr(env, attr, None) if attr else None
        if pure is not None and M2["push"] > 0.0:
            pure = pure.to(dev)
            late = fresh & pure & self._m2_keep
            if bool(late.any()):
                self._interval_time_left[late] = 3.0 + 4.0 * torch.rand(int(late.sum()), device=dev)
            env._xt_m2_excl = pure & ~self._m2_keep
            kw = {**kw, "exclude_attr": "_xt_m2_excl"}
        before = self._active.clone()
        super().__call__(env, env_ids, **kw)
        started = (self._active & ~before).to(env.device)
        t += float(env.step_dt)
        t[fresh.to(env.device)] = 1.0e6
        t[started] = 0.0


def _m2_cmd(env):
    return env.command_manager.get_term("twist").command


def _m2_rec_mask(env):
    t = env.__dict__.get("_xt_m2_tpush")
    if t is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return (t < M2["rec_s"]) & (_m2_cmd(env)[:, 0] > 5.0)


def _m2_gap(env):
    from .phase4_arm20a_env_cfg import _wheel_ids
    pos = env.scene["robot"].data.geom_pos_w[:, _wheel_ids(env)]                # wheel centres, order FL, RL, FR, RR
    d = torch.minimum((pos[:, 0] - pos[:, 1]).norm(dim=1), (pos[:, 2] - pos[:, 3]).norm(dim=1))
    on = (_m2_cmd(env)[:, 0] > 5.0) & (env.episode_length_buf > 1)
    cost = ((0.205 - d) / 0.033).clamp(0.0, 1.0).square()
    flip = env.__dict__.get("_xt_m2_flip")
    if flip is not None:
        _d2_stat(env, "m2_flip_share", torch.ones_like(on), flip.float())
        _d2_stat(env, "m2_gap_under205_share_flip", on & flip, (d < 0.205).float())
        _d2_stat(env, "m2_gap_under205_share_plateau", on & ~flip, (d < 0.205).float())
        tw = env.command_manager.get_term("twist")
        fast = on & tw.is_dash_env & (_m2_cmd(env)[:, 0] >= 6.5) & (env.episode_length_buf.float() * env.step_dt > 5.0)
        vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
        _d2_stat(env, "m2_dash_vx_flip", fast & flip, vx)
        _d2_stat(env, "m2_dash_vx_plateau", fast & ~flip, vx)
    line = env.__dict__.get("_xt_m2_line")
    if line is not None:
        _d2_stat(env, "m2_line_share", torch.ones_like(on), line["on"].float())
        _d2_stat(env, "m2_line_abs_wz", line["on"], _m2_cmd(env)[:, 2].abs())
    return torch.where(on, cost, torch.zeros_like(cost))


def _m2_knee(env):
    st = getattr(env, "_xt_d2", None)
    if st is None:
        st = env._xt_d2 = _D2State(env)
    ext = env.scene["robot"].data.joint_vel[:, st.calf]             # + = the knee extends (calf angle toward the straight stop)
    on = (_m2_cmd(env)[:, 0] > 5.0) & (env.episode_length_buf > 1)
    cost = ((ext - 11.0) / 2.0).clamp(0.0, 2.0).square().sum(dim=1)
    _d2_stat(env, "m2_knee_over11_share", on, (ext.max(dim=1).values > 11.0).float())
    return torch.where(on, cost, torch.zeros_like(cost))


def _m2_rec(env):
    m = _m2_rec_mask(env)
    v = env.scene["robot"].data.root_link_lin_vel_b
    cmd = _m2_cmd(env)
    err = torch.hypot(v[:, 0] - cmd[:, 0], v[:, 1] - cmd[:, 1])
    _d2_stat(env, "m2_rec_share", torch.ones_like(m), m.float())
    _d2_stat(env, "m2_rec_vx", m, v[:, 0])
    _d2_stat(env, "m2_rec_abs_wz_cmd", m, cmd[:, 2].abs())
    return torch.where(m, err.clamp(max=3.0), torch.zeros_like(err))


def _e_flat_mask_term(env):
    from .phase4_arm20g_env_cfg import _flat_tile, _loaded
    m = _flat_tile(env) & ~_loaded(env)
    if M2_ON:                                    # m2a: the seconds after a push at top command are nobody's teacher rows
        m = m & ~_m2_rec_mask(env)
    env.extras["e_flat_mask"] = m
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _d2_stats(env, env_ids):
    out = {}
    for key, a in getattr(env, "_xt_d2_sum", {}).items():
        cnt, total = (float(v) for v in a)
        if cnt > 0:
            out[key] = total / cnt
        a.zero_()
    c2 = getattr(env, "_xt_d2_stop_n", None)
    if c2 is not None and float(c2[0]) > 0:
        out["resample_stop_of_cohort"] = float(c2[1] / c2[0])
        c2.zero_()
    c = getattr(env, "_xt_d2_n", None)
    if c is not None and float(c[0]) > 0:
        out["resample_free_frac"] = float(c[1] / c[0])
        tot = float(c[2:8].sum())
        for i in range(6):
            out[f"resample_kind{i + 1}_frac"] = float(c[2 + i]) / max(tot, 1.0)
        out["resample_cohort_of_free"] = tot / max(float(c[1]), 1.0)
        c.zero_()
    return out


def arm21d2_env_cfg(play=False):
    cfg = arm21b1c_env_cfg(play)
    if play:
        return cfg
    tw = cfg.commands["twist"]
    cfg.commands["twist"] = _d2_cmd_cfg(tw)(**vars(tw))
    r = cfg.rewards
    r["d_track"] = RewardTermCfg(func=_d2_term("track"), weight=D2_W["track"])
    r["d_over"] = RewardTermCfg(func=_d2_term("over"), weight=-D2_W["over"])
    if D2_W["lin"] > 0.0:
        r["d_lin"] = RewardTermCfg(func=_d2_term("lin"), weight=D2_W["lin"])
    if D2_W["brake"] > 0.0:
        r["d_brake"] = RewardTermCfg(func=_d2_term("brake"), weight=-D2_W["brake"])
    if D2_W["pitch"] > 0.0:
        r["d_pitch"] = RewardTermCfg(func=_d2_term("pitch"), weight=-D2_W["pitch"])
    r["d_yaw"] = RewardTermCfg(func=_d2_term("yaw"), weight=D2_W["yaw"])
    r["d_calf"] = RewardTermCfg(func=_d2_term("calf"), weight=-D2_W["calf"])
    r["d_tuckx"] = RewardTermCfg(func=_d2_term("tuckx"), weight=-D2_W["tuckx"])
    r["d_trackw"] = RewardTermCfg(func=_d2_term("trackw"), weight=-D2_W["trackw"])
    if D6_W["scrub"] > 0.0:
        r["d_scrub"] = RewardTermCfg(func=_d2_term("scrub"), weight=-D6_W["scrub"])
    if D6_W["dwell"] > 0.0:
        r["d_dwell"] = RewardTermCfg(func=_d2_term("dwell"), weight=-D6_W["dwell"])
    if D6_W["guard"] > 0.0:
        r["d_guard"] = RewardTermCfg(func=_d2_term("guard"), weight=D6_W["guard"])
    if E_ON:
        r["e_lim"] = RewardTermCfg(func=_e_term("lim"), weight=-1.0)
        r["e_over"] = RewardTermCfg(func=_e_term("over"), weight=-E["w_over"])
        if E["w_speed"] > 0.0:
            r["e_speed"] = RewardTermCfg(func=_e_term("speed"), weight=E["w_speed"])
        if E["w_fa"] > 0.0:
            r["e_fa"] = RewardTermCfg(func=_e_term("fa"), weight=-E["w_fa"])
        if E["w_trk"] > 0.0:
            r["e_trk"] = RewardTermCfg(func=_e_term("trk"), weight=-E["w_trk"])
    if E_FLAT:
        cfg.terminations["e_flat_mask"] = TerminationTermCfg(func=_e_flat_mask_term)
    import dataclasses as _m2dc
    if M2["mirror"] > 0.0:
        cfg.events["leg_motor_law"] = _m2dc.replace(cfg.events["leg_motor_law"], func=_m2_leg_law)
    if M2["push"] > 0.0 or M2["w_rec"] > 0.0:
        cfg.events["push_force"] = _m2dc.replace(cfg.events["push_force"], func=_M2Push)
    if M2["w_gap"] > 0.0:
        r["m2_gap"] = RewardTermCfg(func=_m2_gap, weight=-M2["w_gap"])
    if M2["w_knee"] > 0.0:
        r["m2_knee"] = RewardTermCfg(func=_m2_knee, weight=-M2["w_knee"])
    if M2["w_rec"] > 0.0:
        r["m2_rec"] = RewardTermCfg(func=_m2_rec, weight=-M2["w_rec"])
    cfg.curriculum["d2_stats"] = CurriculumTermCfg(func=_d2_stats)
    return cfg


def arm21d2_runner_cfg():
    cfg = arm21b1_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.joint_bc:TrackBCPPO"
    if E_FLAT:
        cfg.algorithm.anchor_mask_key = "e_flat_mask"
    cfg.save_interval = int(os.environ.get("XT_D2_SAVE", 10))
    cfg.max_iterations = int(os.environ.get("XT_D2_UPDATES", 100))
    return cfg
# ===================== end Objective D2 =====================
'''

REG = '''

from .phase4_arm21s_env_cfg import arm21d2_env_cfg, arm21d2_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2",
    env_cfg=arm21d2_env_cfg(),
    play_env_cfg=arm21d2_env_cfg(play=True),
    rl_cfg=arm21d2_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
'''

ALG_HEAD, ALG_END = "# ===== Objective D2 TrackBC (27 Nov, Codex 144 / 145) =====", "# ===== end Objective D2 TrackBC ====="
ENV_HEAD = "# ===================== Objective D2 (27 Nov): tracking / turning reward training with command-gated holds ====================="
ENV_END = "# ===================== end Objective D2 ====================="
assert ALG_HEAD in ALG and ALG_END in ALG and ENV_HEAD in ENV and ENV_END in ENV
targets = (
    (os.path.join(root, "xterra_loco", "mjlab", "rl", "joint_bc.py"), ALG, "class TrackBCPPO(", ALG_HEAD, ALG_END,
     ("class JointBCPPO(EstimatorPPO):", "LEGS = tuple(")),
    (os.path.join(d, "phase4_arm21s_env_cfg.py"), ENV, "def arm21d2_env_cfg(", ENV_HEAD, ENV_END,
     ("def arm21b1c_env_cfg(", "def arm21b1_runner_cfg(")),
    (os.path.join(d, "__init__.py"), REG, 'Phase4-ObjD2"', None, None, ('Phase4-ObjB1c"',)),
)
for path, block, marker, head, end, anchors in targets:
    s = open(path, encoding="utf-8", newline="").read()
    name = os.path.basename(path)
    for a in anchors:
        assert a in s, f"D2_PATCH_ANCHOR: {path}: {a!r} not found"
    compile(block, name + " D2 block", "exec")
    eol = "\r\n" if "\r\n" in s else "\n"
    body = block.replace("\n", eol).strip("\r\n")
    suffix = ""
    if marker in s:
        if head is None or body in s:
            print("already patched:", name)
            continue
        assert s.count(head) == 1 and s.count(end) == 1, f"D2_PATCH_MARKERS: {path}"
        i = s.index(head)
        suffix = s[s.index(end, i) + len(end):].strip("\r\n")
        s = s[:i]
        print("replacing the installed D2 block:", name)
    new = s.rstrip("\r\n") + eol + eol + eol + body + eol + ((eol + eol + suffix + eol) if suffix else "")
    compile(new, path, "exec")
    open(path, "w", encoding="utf-8", newline="").write(new)
    print("patched:", name)

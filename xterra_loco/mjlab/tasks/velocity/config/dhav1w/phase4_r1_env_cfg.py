"""rl_ownfast stage r1 (29 Nov 2026): recovery training of p2 @2160 under the braking law the organiser confirmed.

Agreed plan: ``plans/rl_ownfast/06_agreed_plan_r1.md`` (Claude + Codex, two argued rounds). Built on the ObjD2 task
(``arm21d2_env_cfg`` / ``arm21d2_runner_cfg``, the env and trainer of every stage since d2g), it changes:

1. Leg braking torque limited by the measured MOTORING curve on every env ("flip the curve", organiser 29 Nov).
   In ``measured_leg_limits`` the brake limit is ``max(brake_frac * plateau, drive)``, so ``brake_frac = 0`` gives
   brake = drive. Set after ``leg_motor_law`` (which p2 ran with the exact measured law, brake_frac 1.0).
2. Leg stiffness x U(0.85, 1.15) per episode on half of the envs (simulation only; config gains, so deploy.yaml,
   are unchanged). Gate: held speed 5.25 m/s at Kp x 0.8 and 6.44 at x 1.2.
3. Self-contact ends the episode on EVERY tile: the three cross-leg sensors of B1b without their flat-tile mask
   (what ``XT_B_TERM_ALL=1`` does, built in here so the task does not depend on that variable) plus the four same-leg
   calf-hip sensors of C1, with the same failure cost.
4. Paired exposure: episodes that carry 10 kg at a corner (``payload_full_extent_cases`` cases 5-8) on a flat tile,
   with probability ``XT_R1_PAIR_P``, get a turn (vx U(1.5, 4.5), |wz| U(0.5, 1.0), both ways) or a stop (approach
   at 3 / 5 / 7 m/s for U(4, 6) s, then zero for U(4, 6) s), half and half.
5. Per-row features for the per-output BC schedule of ``xterra_loco.mjlab.rl.r1_bc.R1BCPPO``, written every step
   to ``extras["r1_feat"]`` = [obstacle tile, loaded, moving stop, standing blend].

Every setting reads ``XT_R1_<NAME>``; defaults are the agreed values.
"""

from __future__ import annotations

import os

import torch
from mjlab.managers import CurriculumTermCfg, EventTermCfg, TerminationTermCfg

from xterra_loco.mjlab.actuator.measured_leg import MeasuredLegActuator

from . import phase4_arm21s_env_cfg as s21
from .phase4_arm20g_env_cfg import _flat_tile, _twist


def _f(name, default):
    return float(os.environ.get(f"XT_R1_{name}", default))


R1_FLIP = os.environ.get("XT_R1_FLIP", "1") == "1"
R1_KP = (_f("KP_LO", 0.85), _f("KP_HI", 1.15))
R1_KP_NOMINAL_FRAC = _f("KP_NOMINAL_FRAC", 0.5)
R1_PAIR_P = _f("PAIR_P", 1.0)   # corner cases are 4 of 9 at frac 0.3: ~13 % of flat resets (plan: 15 %)
R1_PAIR_TURN_FRAC = _f("PAIR_TURN_FRAC", 0.5)   # share of paired manoeuvres that are turns (the rest are stops)
R1_TURN_VX = (_f("TURN_VX_LO", 1.5), _f("TURN_VX_HI", 4.5))
R1_TURN_WZ = (_f("TURN_WZ_LO", 0.5), _f("TURN_WZ_HI", 1.0))
R1_STOP_VX = tuple(float(v) for v in os.environ.get("XT_R1_STOP_VX", "3,5,7").split(","))
R1_STOP_HOLD = (_f("STOP_HOLD_LO", 4.0), _f("STOP_HOLD_HI", 6.0))
R1_TURN_HOLD = (6.0, 10.0)
# moving-stop window (agreed plan item 3): from the step the command drops to zero while the robot moves faster than
# STOP_ONSET_V, until at least STOP_MIN_S have passed AND the planar speed stayed below STOP_STILL_V for STOP_STILL_S
# (capped at STOP_MAX_S); then the standing label blends in over STAND_BLEND_S.
R1_STOP_ONSET_V = _f("STOP_ONSET_V", 0.5)
R1_STOP_MIN_S = _f("STOP_MIN_S", 2.0)
R1_STOP_STILL_V = _f("STOP_STILL_V", 0.2)
R1_STOP_STILL_S = _f("STOP_STILL_S", 0.25)
R1_STOP_MAX_S = _f("STOP_MAX_S", 6.0)
R1_STAND_BLEND_S = _f("STAND_BLEND_S", 0.5)
CORNER_CASES = (5, 6, 7, 8)          # deploy_payload.FULL_EXTENT_CASES indices with both |x| and |y| = 7 cm
R1_FEATURES = ("obstacle", "loaded", "stop", "stand_blend")


# --------------------------------------------------------------------------------------------- actuator events
def _r1_motor(env, env_ids):
    """Reset event, after ``leg_motor_law``: measured law with flipped braking, and the per-episode leg Kp scale."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    n = env_ids.numel()
    if n == 0:
        return
    dev = env.device
    scale = R1_KP[0] + torch.rand(n, device=dev) * (R1_KP[1] - R1_KP[0])
    scale = torch.where(torch.rand(n, device=dev) < R1_KP_NOMINAL_FRAC, torch.ones_like(scale), scale)
    kp = env.__dict__.setdefault("_xt_r1_kp", torch.ones(env.num_envs, device=dev))
    kp[env_ids] = scale
    seen = 0
    for a in env.scene["robot"].actuators:
        if not isinstance(a, MeasuredLegActuator):
            continue
        seen += 1
        if R1_FLIP:
            a.law_measured[env_ids] = 1.0
            a.brake_frac[env_ids] = 0.0
        a.stiffness[env_ids] = a.default_stiffness[env_ids] * scale[:, None]   # in place: fused views write through
    assert seen == 2, f"r1: expected the two measured leg banks (hip/thigh, knee), found {seen}"


def _r1_motor_stats(env, env_ids):
    out = {}
    kp = getattr(env, "_xt_r1_kp", None)
    if kp is not None:
        out["r1_kp_mean"] = float(kp.mean())
        out["r1_kp_nominal_frac"] = float((kp == 1.0).float().mean())
    for a in env.scene["robot"].actuators:
        if isinstance(a, MeasuredLegActuator):
            out["r1_brake_frac_max"] = max(out.get("r1_brake_frac_max", 0.0), float(a.brake_frac.max()))
            out["r1_law_measured_min"] = min(out.get("r1_law_measured_min", 1.0), float(a.law_measured.min()))
    return out


# --------------------------------------------------------------------------------------------- contacts
def _r1_b1_contact(env):
    """``_b1b_contact`` on every tile (no flat-tile mask), after clearing contacts latched on the spawn step."""
    from .phase4_arm20a_env_cfg import _wheel_ids
    s21._c1_clear_spawn_latches(env)
    hit = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in s21.B1B_SENSORS:
        hit |= env.scene[name].touched
    hit &= env.episode_length_buf > 1
    if bool(hit.any()):                        # same bookkeeping as _b1b_contact, read by _b1b_stats
        st = env.__dict__.setdefault("_xt_b1b", {})
        pos = env.scene["robot"].data.geom_pos_w[:, _wheel_ids(env)][hit]
        dist = torch.stack([(pos[:, i] - pos[:, j]).norm(dim=1) for i, j, _ in s21.B1B_PAIRS], dim=1)
        near = dist.argmin(dim=1)
        for k, (_, _, name) in enumerate(s21.B1B_PAIRS):
            st[name] = st.get(name, 0.0) + float((near == k).sum())
        st["gap_sum"] = st.get("gap_sum", 0.0) + float(dist.min(dim=1).values.sum())
        lag = getattr(env, "_xt_b1_lag", None)
        if lag is not None:
            for v in s21.B1_LAGS:
                st[f"lag{v}"] = st.get(f"lag{v}", 0.0) + float((lag[hit] == v).sum())
        early = env.episode_length_buf[hit].float() * float(env.step_dt) < 3.0
        st["early"] = st.get("early", 0.0) + float(early.sum())
        st["n"] = st.get("n", 0.0) + float(hit.sum())
    return hit


# --------------------------------------------------------------------------------------------- paired exposure
def _r1_mark_fresh(env, env_ids):
    """Reset event (runs before the command manager resets): flag the envs whose next command draw starts an episode."""
    fresh = env.__dict__.setdefault("_xt_r1_fresh", torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
    if env_ids is None:
        fresh[:] = True
    else:
        fresh[env_ids.to(env.device, dtype=torch.long)] = True


def _r1_cmd_cfg(base):
    """Command cfg: the ObjD2 command (lanes, sprint cohort, D cohort) with the r1 paired manoeuvres on top."""
    from dataclasses import dataclass

    @dataclass(kw_only=True)
    class R1CommandCfg(type(base)):
        def build(self, env):
            cmd = super().build(env)
            cls = type(cmd)

            class R1Command(cls):
                def _r1_set(self, ids, vx, wz, hold, kind):
                    self.vel_command_b[ids, 0] = vx.to(self.vel_command_b.dtype)
                    self.vel_command_b[ids, 1] = 0.0
                    self.vel_command_b[ids, 2] = wz.to(self.vel_command_b.dtype)
                    self.vel_command_w[ids] = self.vel_command_b[ids]
                    self.is_heading_env[ids] = False
                    self.is_world_env[ids] = False
                    self.is_standing_env[ids] = False
                    for flag in ("is_atcap_env", "is_sprint_env"):
                        f = getattr(self, flag, None)
                        if f is not None:
                            f[ids] = False
                    stand = getattr(self._env, "_xt_a20a_stand", None)
                    if stand is not None:
                        stand[ids] = 0.0
                    self.time_left[ids] = hold
                    k = getattr(self, "d2_kind", None)
                    if k is not None:
                        k[ids] = kind
                        self._d2_set[ids] = self.vel_command_b[ids, :3].float()

                def _resample_command(self, env_ids):
                    super()._resample_command(env_ids)
                    e, dev = self._env, self.device
                    stage = e.__dict__.setdefault("_xt_r1_stage", torch.zeros(e.num_envs, dtype=torch.long, device=dev))
                    fresh = e.__dict__.setdefault("_xt_r1_fresh", torch.zeros(e.num_envs, dtype=torch.bool, device=dev))
                    cnt = e.__dict__.setdefault("_xt_r1_cnt", torch.zeros(6, device=dev))
                    if env_ids.numel() == 0:
                        return
                    st = stage[env_ids]
                    is_fresh = fresh[env_ids]
                    fresh[env_ids] = False
                    stage[env_ids[is_fresh]] = 0
                    st = torch.where(is_fresh, torch.zeros_like(st), st)
                    # stop, stage 1 -> 2: the approach ended, command zero
                    go = env_ids[st == 1]
                    if go.numel():
                        z = torch.zeros(go.numel(), device=dev)
                        hold = R1_STOP_HOLD[0] + torch.rand(go.numel(), device=dev) * (R1_STOP_HOLD[1] - R1_STOP_HOLD[0])
                        self._r1_set(go, z, z, hold, 7)
                        stage[go] = 2
                        cnt[3] += go.numel()
                    done = env_ids[(st == 2) | (st == 3)]                      # manoeuvre over: normal commands
                    stage[done] = 0
                    # new episodes: 10 kg at a corner, flat tile, not a dash / standing row -> paired manoeuvre
                    cand = env_ids[is_fresh]
                    if cand.numel() == 0:
                        return
                    case = getattr(e, "_xt_full_case", None)
                    loaded = getattr(e, "_xt_loaded", None)
                    if case is None or loaded is None:
                        return
                    _, col = self.current_tiles()
                    ok = (loaded[cand] & (case[cand] >= CORNER_CASES[0]) & (case[cand] <= CORNER_CASES[-1])
                          & (col[cand] == self.flat_col) & ~self.is_dash_env[cand])
                    cnt[0] += cand.numel()
                    cnt[1] += ok.float().sum()
                    pick = cand[ok & (torch.rand(cand.numel(), device=dev) < R1_PAIR_P)]
                    if pick.numel() == 0:
                        return
                    turn = torch.rand(pick.numel(), device=dev) < R1_PAIR_TURN_FRAC
                    t_ids, s_ids = pick[turn], pick[~turn]
                    if t_ids.numel():
                        m = t_ids.numel()
                        vx = R1_TURN_VX[0] + torch.rand(m, device=dev) * (R1_TURN_VX[1] - R1_TURN_VX[0])
                        sg = torch.where(torch.rand(m, device=dev) < 0.5, -1.0, 1.0)
                        wz = sg * (R1_TURN_WZ[0] + torch.rand(m, device=dev) * (R1_TURN_WZ[1] - R1_TURN_WZ[0]))
                        hold = R1_TURN_HOLD[0] + torch.rand(m, device=dev) * (R1_TURN_HOLD[1] - R1_TURN_HOLD[0])
                        self._r1_set(t_ids, vx, wz, hold, 5)
                        stage[t_ids] = 3
                        cnt[2] += m
                    if s_ids.numel():
                        m = s_ids.numel()
                        choices = torch.tensor(R1_STOP_VX, device=dev)
                        vx = choices[torch.randint(len(R1_STOP_VX), (m,), device=dev)]
                        hold = R1_STOP_HOLD[0] + torch.rand(m, device=dev) * (R1_STOP_HOLD[1] - R1_STOP_HOLD[0])
                        kind = torch.where(vx < 4.0, 3, 4)
                        self._r1_set(s_ids, vx, torch.zeros(m, device=dev), hold, kind)
                        stage[s_ids] = 1
                        cnt[4] += m

            cmd.__class__ = R1Command
            return cmd

    return R1CommandCfg


# --------------------------------------------------------------------------------------------- row features
def _r1_feat_term(env):
    """Every policy step: extras["r1_feat"] [N, 4] = obstacle tile, loaded, moving stop, standing blend.
    Terminates nothing (same pattern as the B1c / E mask terms; the trainer carries it to the transition)."""
    n, dev = env.num_envs, env.device
    dt = float(env.step_dt)
    st = env.__dict__.get("_xt_r1_stop")
    if st is None:
        st = env._xt_r1_stop = {
            "prev_zero": torch.ones(n, dtype=torch.bool, device=dev),
            "active": torch.zeros(n, dtype=torch.bool, device=dev),
            "t": torch.zeros(n, device=dev), "still": torch.zeros(n, device=dev),
            "since_end": torch.full((n,), 1e3, device=dev),
        }
    tw = _twist(env)
    c = tw.vel_command_b[:, :3]
    zero = c.abs().amax(dim=1) < 0.05
    v = env.scene["robot"].data.root_link_lin_vel_b[:, :2].norm(dim=1)
    new_ep = env.episode_length_buf <= 1
    st["active"][new_ep] = False
    st["since_end"][new_ep] = 1e3
    st["prev_zero"][new_ep] = zero[new_ep]
    onset = zero & ~st["prev_zero"] & (v > R1_STOP_ONSET_V)
    st["active"] |= onset
    st["t"] = torch.where(onset, torch.zeros_like(st["t"]), st["t"] + dt)
    st["still"] = torch.where(v < R1_STOP_STILL_V, st["still"] + dt, torch.zeros_like(st["still"]))
    st["active"] &= zero                                                   # a new non-zero command ends it
    end = st["active"] & (((st["t"] >= R1_STOP_MIN_S) & (st["still"] >= R1_STOP_STILL_S)) | (st["t"] >= R1_STOP_MAX_S))
    st["active"] &= ~end
    st["since_end"] = torch.where(end, torch.zeros_like(st["since_end"]), st["since_end"] + dt)
    st["prev_zero"] = zero
    blend = (st["since_end"] / max(R1_STAND_BLEND_S, 1e-6)).clamp(0.0, 1.0)
    obstacle = ~_flat_tile(env)
    loaded = getattr(env, "_xt_loaded", None)
    loaded = torch.zeros(n, dtype=torch.bool, device=dev) if loaded is None else loaded
    env.extras["r1_feat"] = torch.stack((obstacle.float(), loaded.float(), st["active"].float(), blend), dim=1)
    acc = env.__dict__.setdefault("_xt_r1_feat_acc", torch.zeros(5, device=dev))
    acc += torch.stack((obstacle.float().sum(), loaded.float().sum(), st["active"].float().sum(),
                        (zero & ~st["active"]).float().sum(), torch.tensor(float(n), device=dev)))
    return torch.zeros(n, dtype=torch.bool, device=dev)


def _r1_stats(env, env_ids):
    out = _r1_motor_stats(env, env_ids)
    acc = getattr(env, "_xt_r1_feat_acc", None)
    if acc is not None and float(acc[4]) > 0:
        for i, k in enumerate(("obstacle", "loaded", "stop", "stand")):
            out[f"r1_frac_{k}"] = float(acc[i] / acc[4])
        acc.zero_()
    cnt = getattr(env, "_xt_r1_cnt", None)
    if cnt is not None and float(cnt[0]) > 0:
        out["r1_fresh_eligible_frac"] = float(cnt[1] / cnt[0])
        out["r1_turn_assigned_frac"] = float(cnt[2] / cnt[0])
        out["r1_stop_assigned_frac"] = float(cnt[4] / cnt[0])
        out["r1_stop_zero_reached"] = float(cnt[3] / cnt[4].clamp(min=1.0))
        cnt.zero_()
    return out


# --------------------------------------------------------------------------------------------- env and runner
def r1_env_cfg(play: bool = False):
    cfg = s21.arm21d2_env_cfg(play)
    if play:
        return cfg
    assert "leg_motor_law" in cfg.events, sorted(cfg.events)
    cfg.events["r1_motor"] = EventTermCfg(func=_r1_motor, mode="reset")            # after leg_motor_law
    cfg.events["r1_mark_fresh"] = EventTermCfg(func=_r1_mark_fresh, mode="reset")
    tw = cfg.commands["twist"]
    cfg.commands["twist"] = _r1_cmd_cfg(tw)(**vars(tw))
    # same-leg calf-hip contact (C1 block), every tile, same failure cost as the cross-leg contact
    terms = cfg.terminations
    assert terms["b1_contact"].func is s21._b1b_contact, "R1_B1B_CONTACT_ANCHOR"
    cfg.scene.sensors = (*cfg.scene.sensors, *(
        s21._C1ContactCfg(name=name,
                          primary=s21._C1ContactMatch(mode="geom", entity="robot", pattern=rf"{leg}_calf_collision[123]"),
                          secondary=s21._C1ContactMatch(mode="geom", entity="robot", pattern=f"{leg}_hip_collision"),
                          fields=("found", "force"), reduce="netforce", num_slots=1)
        for leg, name in zip(s21._C1_LEGS, s21._C1_CONTACTS)
    ))
    terms["b1_contact"] = s21._c1_replace(terms["b1_contact"], func=_r1_b1_contact)
    terms["c1_calf_hip"] = TerminationTermCfg(func=s21._c1_calf_hip)
    if s21.B1B_FAIL > 0.0:
        old = cfg.rewards["b1_contact_fail"]
        assert old.func is s21._b1b_fail, "R1_B1B_COST_ANCHOR"
        cfg.rewards["b1_contact_fail"] = s21._c1_replace(old, func=s21._c1_contact_fail)
    terms["r1_feat"] = TerminationTermCfg(func=_r1_feat_term)
    cfg.curriculum["r1_stats"] = CurriculumTermCfg(func=_r1_stats)
    return cfg


def r1_runner_cfg():
    cfg = s21.arm21d2_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.r1_bc:R1BCPPO"
    cfg.experiment_name = "mjlab/dhav1w_rlownfast"
    cfg.run_name = "r1"
    cfg.algorithm.learning_rate = float(os.environ.get("XT_B_LR", 2e-5))   # p2 / d5 recipe
    cfg.save_interval = int(os.environ.get("XT_R1_SAVE", 10))
    cfg.max_iterations = int(os.environ.get("XT_R1_UPDATES", 90))
    return cfg

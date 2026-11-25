"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "stride" (Exp A9): A8c
(landing, cap holds) with room for a longer front reach and a longer paid
stroke, a flat ceiling above 6.5 m/s and a floor under every certified cap.
Train with :func:`.split_vpies_stride_rl_cfg.dhav1w_split_vpies_stride_ppo_runner_cfg`
(A7 actor), warm-started from A8b run 2026-11-25_17-25-33_a8b_settle
``model_500.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_landing_hold.dhav1w_phase2_split_vpies_landing_hold_env_cfg`.
Rewards change only in the parameters of three existing terms; nothing new
is paid, so no new way to farm reward is opened.

Why (MuJoCo, 6.0 m/s command, steady window, same deploy.yaml motor model)
  A8b model_500 holds 5.91 m/s at 4.06 strides/s, 1.45 m stride, front axle
  from -14 to +8 cm of its hip, front thigh range 32 deg at 8 rad/s peak
  (no-load 19). s77 (rith-run Robust3) holds 6.24 m/s at 3.37 strides/s,
  1.85 m stride, front axle -16 to +23 cm, thigh 60 deg at 13 rad/s, and is
  still a trot (diagonal correlation 0.67). The extra speed is stride, driven
  by thigh speed this lineage leaves unused, not wheels (both run the rear
  wheels near the 40 rad/s motor ceiling, where the wheels add no thrust).
  This lineage pays the stroke only inside A4's window (front -4..+12,
  rear -14..+2 cm) and A8 prices any front landing past 10 cm ahead of the
  hip, so a longer reach earns nothing and costs a penalty.

Changes against A8c
  1. ``stance_sweep`` window: front -12..+16 cm, rear -26..+2 cm around each
     hip (centres +0.02 / -0.12, half 0.14). Paid stroke per stance capped at
     2 x 0.14 - 0.03 = 25 cm (A8c: 13 cm). The rear's front end stays at
     +2 cm, so with both same-side wheels at their window ends the rim gap is
     the hip spacing 0.447 - 0.12 - 0.02 - 2 x 0.086 = 0.135 m (A5's figure).
     Weight 2.0 -> 1.7 so the current gait's pay is unchanged: A7 model_200
     at a 6.0 m/s command in this env (flat, 32 envs, 3-7 s) earns 0.555/s
     with A8c's window and 0.656/s with this one at weight 2, i.e. 0.558/s
     at 1.7 (forward tracking 2.80/s). Only a longer stroke earns more,
     bounded at 25 cm per stance.
  2. ``front_touchdown_ahead`` ``x_max`` 0.10 -> 0.15 m (train-env measure:
     this env lands ~3.4 cm further ahead than MuJoCo for the same policy, so
     this is ~11-12 cm in MuJoCo; s77 reaches +23 cm, which stays priced).
  3. Speed cap: flat ceiling 6.5 -> 7.0 m/s (``target`` 7.0, other columns'
     fractions rescaled so their ceilings stay 5.2 / 2.0 / 2.5), A8c's
     demote bar (0.12) kept, and a floor under each column's cap
     (``min_cap_by_column``: flat 5.5, uneven 4.8 m/s) so a warm-start
     transient or the tighter demote bar cannot walk a certified cap down.
     Below the floor a bad window just does not raise the cap.

Hack and collapse guards (all kept from A8 / A8b / A8c)
  - A stance that brakes on net pays no stroke (``stance_sweep``'s impulse
    check), ``front_stance_braking`` prices front braking and the landing cap
    (now 15 cm) prices planting far ahead to lengthen the stroke.
  - The stroke is signed and measured on the contact substeps only: a knee
    folding against the thigh takes back what the thigh swept; a slide is
    priced by ``wheel_contact_slip``.
  - Knee-trunk guard (``front_thigh_back_stop``), wheel-centre guard
    (``wheel_clearance``), self-collision termination, wheel soft limit
    40/42 rad/s, trot reward: unchanged.
  - Not changed on purpose: ``wheel_air_time`` (a longer air cap would pay
    flight directly, the flying-trot route) and every weight but the sweep's.

Stop rule (MuJoCo, every checkpoint, 6.0 m/s command): diagonal correlation
>= 0.5, no-wheel-down share <= 60 %, wheel peak <= 40 rad/s, knee-trunk min
clearance >= 7 cm, no falls in the 31-command sweep; progress = stride
> 1.45 m and held speed > 5.91 m/s.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .phase2_env_cfg_split_vpies_landing_hold import dhav1w_phase2_split_vpies_landing_hold_env_cfg

# ---- 1. stroke window ----
_SWEEP_CENTER = (0.02, 0.02, -0.12, -0.12)  # m ahead of each hip, FL FR RL RR (A8c: 0.04 / -0.06)
_SWEEP_HALF = 0.14  # m (A8c: 0.08)
_SWEEP_WEIGHT = 1.7  # A8c 2.0; A7 model_200 at 6.0 m/s in this env earns 0.555/s at A8c's window, 0.656/s at this one (weight 2)

# ---- 2. front landing cap ----
_TD_AHEAD_X_MAX = 0.15  # m, train-env measure (A8: 0.10)

# ---- 3. speed cap ----
_TARGET = 7.0  # m/s, flat ceiling (A8c: 6.5)
_CEILINGS = {"flat": 7.0, "uneven": 5.2, "blocks": 2.0, "hurdles": 2.5}  # m/s, A8c's except flat
_MIN_CAPS = {"flat": 5.5, "uneven": 4.8}  # m/s


def dhav1w_phase2_split_vpies_stride_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_landing_hold_env_cfg(play=play)

    # ================= 1. longer paid stroke =================
    sweep = cfg.rewards["stance_sweep"]
    sweep.params = {**sweep.params, "window_center": _SWEEP_CENTER, "window_half": _SWEEP_HALF}
    sweep.weight = _SWEEP_WEIGHT

    # ================= 2. longer front reach allowed =================
    ahead = cfg.rewards["front_touchdown_ahead"]
    ahead.params = {**ahead.params, "x_max": _TD_AHEAD_X_MAX}

    if not play:
        # ================= 3. cap: higher ceiling, floor under it =================
        speed = cfg.curriculum["speed_terrain_levels"].params
        speed["target"] = _TARGET
        speed["column_fracs"] = {n: c / _TARGET for n, c in _CEILINGS.items()}
        speed["min_cap_by_column"] = dict(_MIN_CAPS)

    return cfg

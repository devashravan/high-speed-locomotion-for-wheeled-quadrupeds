"""dhav1w ``phase4_gait``: teach Stab2-250 a long-stroke, short-flight trot and a level launch on the measured
leg curve (Claude + Codex rounds 40-43, chosen by the team lead on 23 Nov; ``D:/inter iit/collab/CODEX_ROUND43.md``).

Why. Stab2-250 sprints 6.15 m/s on short, bouncing contacts with the axles under or behind the hips (65 ms
stances in the training sim, 1.4 and up to 3.2 body weights per wheel, rear calves on their stops), and it dips
13.6 deg nose-down when it launches; the teammate's Robust3 runs a flying trot (38 ms stances, 107 ms flights,
3.8 body weights) that the team lead does not trust on hardware. On the judge's measured leg curve the
equation model (``analysis/speed_limit/vmax_math.py``, ``gentle_gait.py``) says the trot limit is 8.5-8.7 m/s
(7.2 on the old linear law) and that at 6.0 m/s a much gentler trot fits: 3.36 strides/s, 125 ms on the ground,
24 ms with no wheel down, the wheel landing 16 cm ahead of the hip and leaving 11 cm behind (27 cm stroke), about
0.9 body weights per wheel; 35 ms of flight at 6.5 m/s, and it still fits with 10 kg on top.

Tasks (all on the MEASURED leg law only, ``measured_frac`` 1.0, same runner):
- ``MeasFast`` / ``MeasStab2``: the matched controls - the FastV65 speed env / the Stab2 env with nothing else
  changed. They answer "what does the measured law alone do" and "which env keeps the sprint on Mars".
- ``MeasFastV70``: the FastV70 env (dashes 6.0-7.0 m/s) on the measured law: does a faster command alone move
  the 6.17 m/s that Stab2-250 holds at commands of 6.5 and 7.0?
- ``GaitFast`` / ``GaitStab2``: the same envs plus the stride terms of ``mdp/gait_rewards.py``.
- ``LaunchFast`` / ``LaunchStab2``: the same envs plus ONLY the standing-launch pitch term (Codex round 43: a
  launch-only control on both bases, so the two effects can be told apart).
- ``GaitLaunchFast`` / ``GaitLaunchStab2``: both.
Every task changes rewards only: same events, same commands, same warm start (Stab2-250) and seed as its control.
Runner: 25 critic-only updates, then up to 150 live at a fixed PPO and estimator rate of 1e-5, 48 steps per env,
a checkpoint every 25 (zero-based labels: ``model_174`` holds 175 updates). The measured-law watcher stops a run
that loses the sprint.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .phase4_fast_env_cfg import FAST_STAGES, _fast_env_cfg
from .phase4_motor_env_cfg import _runner
from .phase4_stab_env_cfg import _stab2_env_cfg

GAIT_MEASURED_FRAC = 1.0
GAIT_FREEZE = 25
GAIT_ITERATIONS = 175
GAIT_LR = 1e-5


def _base_env_cfg(play: bool, base: str) -> ManagerBasedRlEnvCfg:
    if base == "fast":
        return _fast_env_cfg(play, FAST_STAGES["V65"])
    if base == "fast70":                     # dashes 6.0-7.0 on 75 % of flat resets, 20 % aimed at the rough column
        return _fast_env_cfg(play, FAST_STAGES["V70"])
    if base == "stab2":
        return _stab2_env_cfg(play)
    raise ValueError(f"unknown base env {base!r}")


def _meas_env_cfg(play: bool, base: str) -> ManagerBasedRlEnvCfg:
    """``base`` env on the measured leg law only (the control of the gait runs)."""
    from mjlab.managers.event_manager import EventTermCfg

    from xterra_loco.mjlab.actuator.measured_leg import measured_leg_law

    from .phase4_deploy_env_cfg import LEG_LAW

    cfg = _base_env_cfg(play, base)
    if play:
        # Codex round 43: the play env installs no motor-law event, so its legs would silently run the linear
        # law. Play on the exact nominal measured motor.
        if "leg_motor_law" not in cfg.events:
            cfg.events["leg_motor_law"] = EventTermCfg(
                func=measured_leg_law, mode="reset",
                params={**LEG_LAW, "measured_frac": 1.0, "exact_frac": 1.0})
        return cfg
    law = cfg.events["leg_motor_law"]
    law.params = {**law.params, "measured_frac": GAIT_MEASURED_FRAC}
    return cfg


def _gait_runner(name: str):
    cfg = _runner(name)
    cfg.max_iterations = GAIT_ITERATIONS
    cfg.save_interval = 25
    cfg.num_steps_per_env = 48
    cfg.algorithm.actor_freeze_updates = GAIT_FREEZE
    cfg.algorithm.schedule = "fixed"
    cfg.algorithm.learning_rate = GAIT_LR
    cfg.algorithm.estimator_learning_rate = GAIT_LR
    cfg.algorithm.anchor_lambda = 0.0
    cfg.algorithm.anchor_lambda_end = 0.0
    return cfg


def phase4_meas_tasks():
    """(suffix, env fn, runner fn) of the measured-law controls."""
    out = []
    for suffix, base in (("MeasFast", "fast"), ("MeasStab2", "stab2"), ("MeasFastV70", "fast70")):
        out.append((suffix, lambda play=False, _b=base: _meas_env_cfg(play, _b),
                    lambda _s=suffix: _gait_runner(f"phase4_{_s.lower()}")))
    return out


# ---------------------------------------------------------------- the gait and launch terms
# Weights. Codex round 43: at most 0.45 per sprint step for the stride qualities (it was 0.90; the tracking terms
# of these envs sum to about 4), paid only within 0.15 m/s of the commanded speed and not at all beyond 0.45 m/s.
# Costs are charged on the command and the terrain alone. Launch: -0.30 x clip((nose-down - 6 deg) / 10 deg)^2
# for the first 2.5 s of a standing start (the command the policy sees, flat column): Stab2-250's dip peaks at
# 13.8 deg 1.22 s after the command, while it stalls at the wheels' top speed, so a 1 s window would miss it.
# At 13.8 deg the term is -0.18, next to the -0.11 that ``flat_orientation`` already charges beyond 6 deg.
GAIT_BONUS = {"stance": 0.12, "place": 0.10, "stroke": 0.08, "period": 0.05, "sync": 0.05, "alt": 0.05}
GAIT_COST = {"bounce": -0.05, "flight": -0.30, "load": -0.20, "overdue": -0.05}
GAIT_LAUNCH_W = -0.30
GAIT_LAUNCH = {"command_name": "twist", "free_deg": 6.0, "norm_deg": 10.0, "window_s": 2.5,
               "v_stand": 0.25, "min_step": 0.3}
GAIT_KINDS = ("gait", "launch", "both")


def _gait_env_cfg(play: bool, base: str, kind: str = "both", launch_w: float | None = None,
                  gait_scale: float = 1.0, dense: bool = False) -> ManagerBasedRlEnvCfg:
    """The measured-law control env of ``base`` plus the stride terms (``kind`` "gait"), the standing-launch
    term ("launch") or both. Rewards and telemetry only: commands and every event of the control are untouched.
    The stride terms bring one sensor (axle positions per substep), the launch term one passive step event (the
    speed before the next step's physics)."""
    from mjlab.managers import CurriculumTermCfg
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg

    from xterra_loco.mjlab.sensor.axle_hip import AxleHipSensorCfg
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr

    assert kind in GAIT_KINDS, kind
    cfg = _meas_env_cfg(play, base)
    if play:
        return cfg
    assert "twist_target" in cfg.commands, sorted(cfg.commands)
    R = cfg.rewards
    if kind in ("gait", "both"):
        wheels = [s_ for s_ in cfg.scene.sensors if s_.name == gr.GAIT_SPEC.sensor_name]
        assert len(wheels) == 1 and wheels[0].history_length == cfg.decimation and wheels[0].reduce == "netforce"
        cfg.scene.sensors = (*cfg.scene.sensors, AxleHipSensorCfg(
            name=gr.AXLE_SENSOR, entity="robot", site_names=gr.AXLE_SITES, body_names=gr.HIP_BODIES,
            history_length=cfg.decimation))
        for key, w in {**GAIT_BONUS, **GAIT_COST}.items():
            if dense:             # the per-substep terms take the place (and the weight) of the per-stride ones
                key = {"stance": "support", "stroke": "sweep"}.get(key, key)
            R[f"gait_{key}"] = RewardTermCfg(func=gr.gait_score, weight=w * gait_scale, params={"key": key})
        cfg.curriculum["gait_stats"] = CurriculumTermCfg(func=gr.gait_stats, params={})
    if kind in ("launch", "both"):
        R["standing_launch_pitch"] = RewardTermCfg(
            func=gr.standing_launch_pitch, weight=GAIT_LAUNCH_W if launch_w is None else launch_w,
            params=dict(GAIT_LAUNCH))
        cfg.events["launch_snapshot"] = EventTermCfg(func=gr.launch_snapshot, mode="step", params={})   # last: after the others
    return cfg


# ---------------------------------------------------------------- Phase4-Cruise: intermediate forward commands
CRUISE_FRAC = 0.30                # of the flat dash resets hold one speed from CRUISE_RANGE to the episode's end
CRUISE_RANGE = (3.5, 5.5)
CRUISE_PEN_W = -1.25              # Codex round 47: per m/s of steady error; next to it the tracking terms lose
CRUISE_PEN = {"command_name": "twist_target", "window_s": 1.0, "settle_s": 2.5, "settle_ramp_s": 1.0,
              "full": (3.5, 5.5), "zero": (3.0, 6.0)}   # ... 1.09 for holding 5.43 at a 4.5 command


def _cruise_env_cfg(play: bool, base: str, penalty: bool) -> ManagerBasedRlEnvCfg:
    """The measured-law control env of ``base`` with the cruise lane (commands only), and with ``penalty`` the
    steady speed-error term of ``mdp/track_rewards.py``. See that module for the measurements behind it."""
    from mjlab.managers.reward_manager import RewardTermCfg

    from xterra_loco.mjlab.tasks.velocity.mdp import track_rewards as tk

    cfg = _meas_env_cfg(play, base)
    if play:
        return cfg
    tw = cfg.commands["twist"]
    tw.dash_cruise_frac = CRUISE_FRAC
    tw.dash_cruise_range = CRUISE_RANGE
    if penalty:
        cfg.rewards["cruise_speed_error"] = RewardTermCfg(func=tk.cruise_speed_error, weight=CRUISE_PEN_W,
                                                          params=dict(CRUISE_PEN))
    return cfg


def phase4_cruise_tasks():
    """(suffix, env fn, runner fn): the cruise lane alone and with the speed-error term, on both bases; their
    controls are ``phase4_meas_tasks`` (same runner, warm start and seed)."""
    out = []
    for suffix, base, pen in (("CruiseFast", "fast", False), ("CruisePenFast", "fast", True),
                              ("CruiseStab2", "stab2", False), ("CruisePenStab2", "stab2", True)):
        out.append((suffix, lambda play=False, _b=base, _p=pen: _cruise_env_cfg(play, _b, _p),
                    lambda _s=suffix: _gait_runner(f"phase4_{_s.lower()}")))
    return out


def phase4_diag_tasks():
    """(suffix, env fn, runner fn): is the drift of the measured-law controls a biased critic or a noisy step?
    ``MeasFastF25`` / ``MeasFastF100``: the MeasFast env, the velocity estimator frozen (its rate 0), 25 or 100
    critic-only updates, then 50 live updates at the same 1e-5, a checkpoint every 5 updates. If a critic warmed
    four times longer loses the sprint as fast after the release, the critic is not the cause (Codex round 45)."""
    out = []
    for suffix, freeze in (("MeasFastF25", 25), ("MeasFastF100", 100)):
        def rl(_s=suffix, _f=freeze):
            cfg = _gait_runner(f"phase4_{_s.lower()}")
            cfg.algorithm.actor_freeze_updates = _f
            cfg.algorithm.estimator_learning_rate = 0.0
            cfg.max_iterations = _f + 50
            cfg.save_interval = 5
            return cfg
        out.append((suffix, lambda play=False: _meas_env_cfg(play, "fast"), rl))
    # ``MeasFastStatic`` (Claude, 24 Nov): is the "drift" the env getting harder under the policy? Every warm
    # start begins the Fast env on terrain row 0 and the rows climb (0.3 -> 2.7 in 175 updates on Mars, 1.5 in 200
    # on the laptop's 192 envs, where Stab2-250 was made), and the hazard target caps rise as the fleet earns
    # them. Here nothing is promoted: rows stay where they start, the caps keep their first values. Same runner
    # as MeasFast. If the sprint holds, the loss in the other runs is adaptation to the rising difficulty.
    def static_env(play: bool = False):
        cfg = _meas_env_cfg(play, "fast")
        if play:
            return cfg
        lv = cfg.curriculum["terrain_levels"]
        lv.params = {**lv.params, "promote_ratio": 1.0e9, "promote_ratio_by_terrain": {}}
        caps = cfg.curriculum["terrain_target_caps"]
        caps.params = {**caps.params, "step": 0.0}
        return cfg
    out.append(("MeasFastStatic", static_env, lambda: _gait_runner("phase4_measfaststatic")))
    # Anti-drift controls (Claude + Codex round 52), the MeasFast env with NO new reward. Every fine-tune so far
    # lost the sprint and flattened the command -> speed map at the same rate, and the drifted control is worse
    # on its own training reward (5.28 -> 4.96 per second over the whole env, tools/reward_full_probe.py): at
    # LR 1e-5 one update is a KL of 0.0047, and Stab2-250 is a checkpoint we selected for being the best.
    # ``MeasFastLR3``: PPO rate 3e-6 after the thaw (about a tenth of the KL per update).
    # ``MeasFastAnchor``: rate 1e-5 and the reference anchor of ``rl/estimator.py`` (a pull of the action means
    # toward the start policy on the rollout states, 8 extra steps per update) at a constant 0.1.
    def lr3():
        cfg = _gait_runner("phase4_measfastlr3")
        cfg.algorithm.learning_rate = 3.0e-6
        return cfg

    def anchor(lam=0.1, name="phase4_measfastanchor"):
        cfg = _gait_runner(name)
        cfg.algorithm.anchor_lambda = lam
        cfg.algorithm.anchor_lambda_end = lam
        return cfg
    out.append(("MeasFastLR3", lambda play=False: _meas_env_cfg(play, "fast"), lr3))
    out.append(("MeasFastAnchor", lambda play=False: _meas_env_cfg(play, "fast"), anchor))
    # the dose bracket: the same anchor ten times stronger (if 0.1 is too weak to hold and 1.0 holds, the
    # anchor works and the weight is the knob; if neither holds, the anchor is not the fix)
    def e1():
        cfg = _gait_runner("phase4_measfaste1")
        cfg.algorithm.live_learning_epochs = 1
        return cfg
    out.append(("MeasFastE1", lambda play=False: _meas_env_cfg(play, "fast"), e1))
    out.append(("MeasFastAnchor1", lambda play=False: _meas_env_cfg(play, "fast"),
                lambda: anchor(1.0, "phase4_measfastanchor1")))
    return out


def phase4_gait_sweep_tasks():
    """(suffix, env fn, runner fn): launch-only runs with a stronger pitch weight. LaunchFast at -0.30 took the
    evaluator's launch dip from 13.8 to 12.0 deg and 5 m/s from 3.04 to 2.62 s by update 100, short of the 8 deg
    gate, so the next arm is -1.0 (Codex rounds 44-45)."""
    out = []
    for suffix, base, w in (("LaunchFastW10", "fast", -1.0), ("LaunchStab2W10", "stab2", -1.0)):
        out.append((suffix, lambda play=False, _b=base, _w=w: _gait_env_cfg(play, _b, "launch", _w),
                    lambda _s=suffix: _gait_runner(f"phase4_{_s.lower()}")))
    # Stride weights. GaitFast (bonus at most 0.45, Codex round 43) against MeasFast at update 100, training-sim
    # probe: support run 30 ms both, 4.9 strides per wheel per second both, run start -0.9 / -0.3 cm, bounces
    # 0.54 both: no effect on the gait (100 m 17.94 against 18.02 s). At the baseline the ten terms together are
    # about -0.05 per sprint step next to tracking terms of about 4, so the next arms are 4 and 10 times that.
    for suffix, scale in (("GaitFastX4", 4.0), ("GaitFastX10", 10.0)):
        out.append((suffix, lambda play=False, _k=scale: _gait_env_cfg(play, "fast", "gait", gait_scale=_k),
                    lambda _s=suffix: _gait_runner(f"phase4_{_s.lower()}")))
    # Dense arm (Claude + Codex round 46): x4, and the stance / stroke payouts per finished stride are replaced by
    # the per-substep support / sweep terms, which pay a 30 ms run a twelfth of the target and a 60 ms run a third.
    for suffix, base in (("GaitDenseFast", "fast"), ("GaitDenseStab2", "stab2")):
        out.append((suffix, lambda play=False, _b=base: _gait_env_cfg(play, _b, "gait", gait_scale=4.0, dense=True),
                    lambda _s=suffix: _gait_runner(f"phase4_{_s.lower()}")))
    return out


def phase4_gait_tasks():
    """(suffix, env fn, runner fn): the stride, launch-only and combined runs on both bases; their controls are
    ``phase4_meas_tasks``."""
    out = []
    for suffix, base, kind in (("GaitFast", "fast", "gait"), ("LaunchFast", "fast", "launch"),
                               ("GaitStab2", "stab2", "gait"), ("LaunchStab2", "stab2", "launch"),
                               ("GaitLaunchFast", "fast", "both"), ("GaitLaunchStab2", "stab2", "both")):
        out.append((suffix, lambda play=False, _b=base, _k=kind: _gait_env_cfg(play, _b, _k),
                    lambda _s=suffix: _gait_runner(f"phase4_{_s.lower()}")))
    return out

"""SprintTrotStrideLegClearFlyTrotRsiHipRefRowCaps: RsiWide with a reference
the hip-abduction motors can hold, and one speed cap per terrain row band.

Why (RsiImit -> RowCapsH12Phase -> RowCapsNearAskH12Phase, 2026-11-21/22):

* The flat speed cap has not risen since RsiImit (6.0-6.3 m/s from ~39800;
  sim2sim ~5.25 m/s), and the stages after model_43200 lowered it: RowCaps
  to 5.8, NearAsk to 4.5 m/s by 47200, while the fast expert's share of the
  data fell 0.15 -> 0.016 (fewer high commands, less fast data, larger at-cap
  error, the next demotion). The flat share of the fast expert's data stayed
  53-60%, so the fast expert was not taken over by the rough columns.
* The reference asked for more ground force than the wheels can transmit.
  The trajectory optimisation is planar: it used friction mu 0.8 for the
  forward force alone (training's easy rows draw 0.6-1.0), and it never saw
  the hip-abduction motor (40 N.m). Each stance wheel touches 0.144 m outboard
  of its abduction axis, so the motor must hold ``0.144 Fz - z Fy``; on the
  reference's loads (peak Fz 350-790 N) that is 50-114 N.m unless the wheel
  pushes inward (``Fy``) out of the same friction budget. The policy does
  exactly that: model_43200 on a flat 5.5 m/s dash holds its hips at p95
  12-22 N.m under wheel loads up to 450 N (effective lever 0.04-0.07 m,
  ``scratchpad hip_load_probe.py``), so its forward friction is smaller than
  the reference assumed. The policy never took the reference's gait (period
  0.26-0.32 s and ~0.02 s flights since model_35900, against 0.57-0.67 s and
  long flights at 5-5.5 m/s), and a higher command made it slower.
* The gait-phase estimator added nothing: replacing its output by its mean
  changes the action by <1% and leaves the closed-loop speeds unchanged
  (``scratchpad phase_ablation_probe.py``, model_44000 / 44900). Two GPUs
  (twice the samples) did not raise the cap either. Neither is kept.
* Over-asked commands (RowCaps / NearAsk) brought no measured gain and show
  the actor commands it is not paid to reach. Not kept.
* Per-row-band caps did what they were for: in NearAsk the easy rows rose
  (blocks rows 0-4 2.75 -> 4.5, drop 4.5, uneven 5.0 m/s) while the hard rows
  stayed low; in the scratch Settle run blocks rows 0-4 went 2.0 -> 4.5. Kept,
  with RsiWide's row-faded references and rough-column reference starts.

Changes vs RsiWide (``sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg``):

* Reference ``to_rsi_reference_hip.py`` (:func:`apply_to_reference`): the same
  speed-capped trajectory optimisation at mu 0.6 with the hip-abduction torque
  ``0.144 Fz - z Fy`` <= 36 N.m (0.9 of 40, leaving 4 N.m for the roll loads
  the planar model does not see) and the inward force ``Fy`` sharing the
  friction cone with the forward one, ``Fx^2 + Fy^2 <= (0.6 Fz)^2``
  (``scripts/sprint_feasibility_to.py --abd_torque_max 36 --mu 0.6
  --speed_frac 1.0``, ``runs/to_hipfric``; each point warm-started from the
  ``runs/to_hipcap`` solution with every Fz <= 250 N, which is feasible here,
  or from a neighbour on the same gait branch so the period falls smoothly
  with speed: 0.95 -> 0.42 s at 0 kg, 0.92 -> 0.36 s at 10 kg, 0.91 -> 0.35 s
  at 15 kg over 4.0 -> 7.0 m/s). 7.5 m/s did not solve for any payload or
  warm start, so the grid ends at 7.0 and reference starts are drawn from
  4.0-7.0 m/s (was 7.5).
  Reference starts, the joint, trunk and stride-period references and the
  ``sprint_pitch`` target (the solutions' mean pitch) all read it.
* Per-row-band speed caps (training only,
  :func:`.sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg.apply_row_band_caps`,
  ``ROW_EDGES`` as RowCaps). A ``--resume`` from a per-column checkpoint
  (RsiImit's model_43200) seeds each column's bands at its cap.

No phase target, no over-ask. Actor observations, network and deploy
contract are RsiWide's (and so RsiImit's): model_43200 resumes as it is.
"""

from types import ModuleType

from mjlab.envs import ManagerBasedRlEnvCfg

from . import to_rsi_reference_hip as ref
from .sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg import apply_row_band_caps

ROW_EDGES = (5, 10, 15)  # bands of rows 0-4, 5-9, 10-14, 15-19, as RowCaps
# reward -> the reference table it reads besides the grids and the period
REF_TABLES = {"sprint_joint_ref": "JOINT_REF", "sprint_trunk_ref": "BASE", "sprint_stride_period_to": None}


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_hip_ref_row_caps_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg(play=play)
    apply_to_reference(cfg, ref)
    apply_row_band_caps(cfg, ROW_EDGES)
    return cfg


def mean_pitch_grid(module: ModuleType) -> tuple[tuple[float, ...], ...]:
    """Each solution's trunk pitch averaged over its cycle [rad, + nose down]."""
    return tuple(tuple(round(sum(b[1]) / len(b[1]), 5) for b in row) for row in module.BASE)


def apply_to_reference(cfg: ManagerBasedRlEnvCfg, module: ModuleType) -> None:
    """Point the reference starts, the reference rewards and the ``sprint_pitch``
    target at the trajectory-optimisation module ``module`` (written by
    ``scripts/make_to_rsi_reference.py``)."""
    rsi = cfg.commands["rsi"]
    v0, v1 = module.V_GRID[0], module.V_GRID[-1]
    lo, hi = rsi.v_range
    assert lo <= v1 and hi >= v0, (rsi.v_range, module.V_GRID)
    rsi.v_range = (max(lo, v0), min(hi, v1))  # starts only on speeds the module solved
    rsi.lag_v_max = min(rsi.lag_v_max, v1)
    rsi.reference_module = module.__name__
    R = cfg.rewards
    for name, table in REF_TABLES.items():
        p = R[name].params
        assert {"v_grid", "kg_grid", "period_grid"} <= set(p), (name, sorted(p))
        p["v_grid"], p["kg_grid"], p["period_grid"] = module.V_GRID, module.KG_GRID, module.PERIOD
        if table is not None:
            key = {"JOINT_REF": "joint_ref", "BASE": "base_ref"}[table]
            assert key in p, (name, key)
            p[key] = getattr(module, table)
    p = R["sprint_pitch"].params
    p["v_grid"], p["kg_grid"], p["pitch_grid"] = module.V_GRID, module.KG_GRID, mean_pitch_grid(module)

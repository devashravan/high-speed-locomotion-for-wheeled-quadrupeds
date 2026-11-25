"""Pre-launch probe for the Deploy tasks: build the real env, reset it a few times, and report
what the agreed gates need (Claude + Codex, 23 Nov):

- leg motor law counts (linear / measured x exact / scattered) and derating share;
- native MuJoCo force range of the leg motors (must exceed the measured law's maximum);
- applied leg torque through the real (fused) actuator path, on the training device, against
  the CPU evaluator's law at the same joint speeds;
- explicit full-extent 10 kg cases: counts and the realized whole-robot COM shift.

    python scripts/mjlab/deploy_probe.py --device cuda:0 --num_envs 256 --resets 4
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--num_envs", type=int, default=64)
    ap.add_argument("--resets", type=int, default=3)
    ap.add_argument("--small_terrain", action="store_true", help="4 x 5 terrain grid (fast build)")
    a = ap.parse_args()

    from mjlab.envs import ManagerBasedRlEnv

    import _actuator
    from xterra_loco.mjlab.actuator.measured_leg import MeasuredLegActuator
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_deploy_env_cfg import (
        dhav1w_phase4_deploy_speed_env_cfg as deploy_env_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.mdp.deploy_payload import FULL_EXTENT_CASES

    cfg = deploy_env_cfg()
    cfg.scene.num_envs = a.num_envs
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if a.small_terrain and gen is not None:
        gen.num_rows, gen.num_cols = 4, 5
    env = ManagerBasedRlEnv(cfg, device=a.device)
    ok = True
    try:
        for _ in range(a.resets):
            env.reset()
        robot = env.scene["robot"]
        legs = [x for x in robot.actuators if isinstance(x, MeasuredLegActuator)]
        print(f"device {a.device}, {a.num_envs} envs, {a.resets} resets; leg actuator groups: {len(legs)}")

        c = getattr(env.unwrapped if hasattr(env, "unwrapped") else env, "_xt_leg_law_counts", None)
        if c is not None:
            c = c.cpu().numpy()
            print(f"leg law draws: linear scattered {c[0, 0]}, linear exact {c[0, 1]}, "
                  f"measured scattered {c[1, 0]}, measured exact {c[1, 1]}")
        der = torch.cat([x.derate_kp[:, :1] for x in legs[:1]]).lt(1.0).float().mean().item()
        print(f"derating active on {100 * der:.0f} % of envs (target ~19 %: 25 % of non-exact)")

        mjm = env.sim.mj_model
        for x in legs:
            ids = [int(i) for i in x._global_ctrl_ids.cpu()]
            fr = mjm.actuator_forcerange[ids]
            need = x.cfg.gear * (38.71 + 3.0) * 1.10
            print(f"{x.cfg.target_names_expr}: native force range {fr[0]}, needed >= {need:.1f}")
            ok &= bool(fr[0, 1] >= need)

        # Applied torque through the FUSED group the trainer runs (its concatenated parameter
        # tensors, all 12 leg columns incl. the knees), with a saturating request, at the agreed
        # motor-unit speeds, both signs, both laws, against the CPU evaluator column by column.
        from mjlab.actuator.actuator import ActuatorCmd
        groups = [g for g in robot._fused_actuator_group._groups if g.actuator_type is MeasuredLegActuator]
        assert len(groups) == 1, f"expected one fused leg group, found {len(groups)}"
        g = groups[0]
        wm = torch.tensor([0.0, 10.0, 15.0, 19.0, 24.33, 26.0], device=a.device)
        rows = torch.cat([wm, -wm])
        k = rows.numel()
        assert g.params["law_measured"].shape[0] >= k, "need at least 12 envs"
        gear = g.params["gear"][:k]
        ncol = gear.shape[1]
        print(f"fused leg group: {ncol} columns, gears {sorted(set(gear[0].tolist()))}")
        for law in (0.0, 1.0):
            params = {name: g.params[name][:k].clone() for name in MeasuredLegActuator.param_names}
            params["law_measured"][:] = law
            params["drive_offset"][:] = 0.0
            params["brake_frac"][:] = 1.0
            params["derate_kp"][:] = 1.0
            params["saturation_effort"][:] = params["sat_nominal"]
            params["velocity_limit_motor"][:] = params["vel_nominal"]
            params["force_limit"][:] = params["sat_nominal"]
            vel = rows[:, None].expand(k, ncol) / gear
            z = torch.zeros_like(vel)
            for sign in (1.0, -1.0):
                cmd = ActuatorCmd(position_target=z, velocity_target=z, effort_target=z + sign * 1e3, pos=z, vel=vel)
                got = MeasuredLegActuator.control_law(params, cmd).double().cpu().numpy()
                err = 0.0
                for c in range(ncol):
                    knee = float(gear[0, c]) == 2.0
                    name = "FL_calf_joint" if knee else "FL_thigh_joint"
                    sat, vnl = (80.0, 9.51575) if knee else (40.0, 19.0315)
                    dep = {"actuator": {"kind": ["dc_motor"], "saturation_effort": [sat], "velocity_limit": [vnl]}}
                    ref_model = _actuator.ActuatorModel([name], [sat], dep, argparse.Namespace(
                        actuator_model="auto", leg_curve="measured" if law else "linear"))
                    ref = np.array([ref_model.limits(np.array([v]))[1 if sign > 0 else 0][0]
                                    for v in vel[:, c].cpu().numpy()])
                    err = max(err, float(np.abs(got[:, c] - ref).max()))
                print(f"law {'measured' if law else 'linear'}, request {'+' if sign > 0 else '-'}: "
                      f"max |fused group torque - CPU evaluator| over {ncol} columns = {err:.2e} N.m")
                ok &= err < 0.05          # float32 vs float64 at the 24.33 rad/s cutoff: curve(24.33) = 0.016 N.m

        cc = getattr(env, "_xt_full_case_counts", None)
        if cc is not None:
            print("full-extent 10 kg case counts:", cc.cpu().tolist())
        mark = getattr(env, "_xt_full_case", None)
        sh = getattr(env, "_xt_payload_shift", None)
        if mark is not None and sh is not None:
            full = mark >= 0
            if full.any():
                s = sh[full].cpu().numpy()
                targets = np.array(FULL_EXTENT_CASES)
                d = np.min(np.linalg.norm(s[:, None, :] - targets[None], axis=-1), axis=1)
                print(f"envs carrying an explicit case now: {int(full.sum())}; realized whole-body COM shift: "
                      f"x {s[:, 0].min():+.3f}..{s[:, 0].max():+.3f}, y {s[:, 1].min():+.3f}..{s[:, 1].max():+.3f}, "
                      f"z {s[:, 2].min():+.3f}..{s[:, 2].max():+.3f} m; worst distance to a case target {d.max() * 100:.1f} cm")
                ok &= bool(d.max() < 1e-3)
    finally:
        env.close()
    print("PROBE PASS" if ok else "PROBE FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

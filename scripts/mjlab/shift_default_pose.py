"""Move a velocity-estimator checkpoint to a new default joint pose, keeping the policy.

    python scripts/mjlab/shift_default_pose.py logs/.../model_1200.pt --to tall
    # -> logs/.../model_1200_tall.pt, then:
    python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint9Tall-Dhav1w-Phase3 \
        --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint9_tall --warm_start logs/.../model_1200_tall.pt ...

Judge items 3 / 8: the default joint positions may change (the nominal height
follows). The default pose ``d`` enters the policy twice:

* observations: ``joint_pos_rel = q - d`` (every history frame) and
  ``last_action`` (the raw action, whose meaning is ``target = d + scale * a``);
* actions: ``target = d + scale * a``.

With a new pose ``d'``, the same robot state gives ``x' = x + (d - d')`` on the
joint-position columns, and the same joint TARGET needs ``a' = a + beta`` with
``beta = (d - d') / scale`` (so the last-action columns also shift by ``beta``).
Every network reading those columns gets ``b0 -= W0[:, cols] @ shift`` on its
first layer (actor MLP, velocity estimator, critic), and the actor's output
bias gets ``+ beta``. The shift is left/right symmetric with no hip component,
so the mirror-equivariant mean ``0.5 [f(s) + M_a f(M_s s)]`` moves by exactly
``beta`` too. Result: on the same robot state the new network commands exactly
the same joint targets as the old one (checked at the end, mirror included).
No observation normaliser may be present (checked).

Poses: ``nominal`` (xTerra's ``INIT_STATE``), ``tall``
(``highspeed_stride3_gait_sprint9_env_cfg.TALL_POSE``) and ``spread``
(``highspeed_stride3_gait_sprint10_env_cfg.SPREAD_POSE``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from xterra_loco.mjlab.rl.velocity_estimator import (
    ACTOR_TERMS,
    ESTIMATOR_EXCLUDED_TERMS,
    ESTIMATOR_OUTPUT_DIM,
    ONE_STEP_WIDTH,
    mirror_maps,
)

LEGS = ("FL", "FR", "RL", "RR")
NOMINAL = {"FL": (0.65, -1.44), "FR": (0.65, -1.44), "RL": (0.87, -1.37528), "RR": (0.87, -1.37528)}
SCALE = (0.125, 0.25, 0.25, 5.0)      # hip, thigh, calf, wheel (deploy.yaml action scales)


def pose_vector(pose: dict) -> torch.Tensor:
    """16 joint defaults, interleaved FL, FR, RL, RR x (hip, thigh, calf, wheel)."""
    v = []
    for leg in LEGS:
        thigh, calf = pose[leg]
        v += [0.0, float(thigh), float(calf), 0.0]
    return torch.tensor(v, dtype=torch.float64)


def get_pose(name: str) -> dict:
    if name == "nominal":
        return dict(NOMINAL)
    if name == "tall":
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint9_env_cfg import TALL_POSE
        return dict(TALL_POSE)
    if name == "spread":
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_env_cfg import SPREAD_POSE
        return dict(SPREAD_POSE)
    raise SystemExit(f"unknown pose {name!r} (nominal | tall | spread)")


def shift_vectors(d_old: torch.Tensor, d_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(joint_pos_rel shift, action shift beta), 16 each."""
    dq = d_old - d_new
    beta = dq / torch.tensor(SCALE * 4, dtype=torch.float64)
    return dq, beta


def frame_shift(dq: torch.Tensor, beta: torch.Tensor, hist: int, estimator: bool) -> torch.Tensor:
    """The input shift for a term-major ``hist``-frame vector (actor or estimator)."""
    parts = []
    for name, d in ACTOR_TERMS:
        if estimator and name in ESTIMATOR_EXCLUDED_TERMS:
            continue
        if name == "joint_pos":
            parts.append(dq.repeat(hist))
        elif name == "actions":
            parts.append(beta.repeat(hist))
        else:
            parts.append(torch.zeros(d * hist, dtype=torch.float64))
    return torch.cat(parts)


def shift_first_layer(sd: dict, key: str, shift: torch.Tensor, extra: int = 0) -> None:
    w = sd[f"{key}.weight"]
    assert w.shape[1] == shift.numel() + extra, (key, tuple(w.shape), shift.numel(), extra)
    delta = w[:, : shift.numel()].double() @ shift
    sd[f"{key}.bias"] = (sd[f"{key}.bias"].double() - delta).to(sd[f"{key}.bias"].dtype)


def _forward(sd: dict, x: torch.Tensor, hist: int, mirror: bool) -> torch.Tensor:
    est_cols = []
    off = 0
    for name, d in ACTOR_TERMS:
        if name not in ESTIMATOR_EXCLUDED_TERMS:
            est_cols += list(range(off, off + d * hist))
        off += d * hist

    def f(xx):
        h = xx[:, est_cols]
        for i in (0, 2):
            h = torch.nn.functional.elu(h @ sd[f"estimator.{i}.weight"].double().T + sd[f"estimator.{i}.bias"].double())
        v = h @ sd["estimator.4.weight"].double().T + sd["estimator.4.bias"].double()
        h = torch.cat([xx, v], dim=1)
        for i in (0, 2, 4):
            h = torch.nn.functional.elu(h @ sd[f"mlp.{i}.weight"].double().T + sd[f"mlp.{i}.bias"].double())
        return h @ sd["mlp.6.weight"].double().T + sd["mlp.6.bias"].double()

    out = f(x)
    if mirror:
        oi, osg, ai, asg = mirror_maps(x.shape[1])
        xm = x.index_select(1, oi) * osg.double()
        out = 0.5 * (out + f(xm).index_select(1, ai) * asg.double())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--from", dest="src_pose", default="nominal", help="pose the checkpoint was trained with")
    ap.add_argument("--to", dest="dst_pose", required=True, help="new default pose (nominal | tall | spread)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    src = Path(args.checkpoint)
    ck = torch.load(src, map_location="cpu", weights_only=False)
    sd = dict(ck["actor_state_dict"])
    if any("normalizer" in k for k in sd) or any("normalizer" in k for k in ck.get("critic_state_dict", {})):
        raise SystemExit("observation normaliser present: shift its mean instead (not supported)")
    a_in = sd["mlp.0.weight"].shape[1] - ESTIMATOR_OUTPUT_DIM
    if a_in % ONE_STEP_WIDTH:
        raise SystemExit(f"actor input {a_in} is not a multiple of {ONE_STEP_WIDTH}")
    hist = a_in // ONE_STEP_WIDTH
    d_old, d_new = pose_vector(get_pose(args.src_pose)), pose_vector(get_pose(args.dst_pose))
    dq, beta = shift_vectors(d_old, d_new)

    old_sd = {k: v.clone() for k, v in sd.items()}
    s_actor = frame_shift(dq, beta, hist, estimator=False)
    s_est = frame_shift(dq, beta, hist, estimator=True)
    shift_first_layer(sd, "mlp.0", s_actor, extra=ESTIMATOR_OUTPUT_DIM)
    shift_first_layer(sd, "estimator.0", s_est)
    sd["mlp.6.bias"] = (sd["mlp.6.bias"].double() + beta).to(sd["mlp.6.bias"].dtype)

    out = dict(ck)
    out["actor_state_dict"] = sd
    csd = dict(ck.get("critic_state_dict", {}))
    if "mlp.0.weight" in csd and csd["mlp.0.weight"].shape[1] >= ONE_STEP_WIDTH:
        # The critic's first 60 columns are one frame in the actor's term order
        # (command, gyro, gravity, joint_pos, joint_vel, actions, pose_commands).
        s_crit = torch.cat([frame_shift(dq, beta, 1, estimator=False),
                            torch.zeros(csd["mlp.0.weight"].shape[1] - ONE_STEP_WIDTH, dtype=torch.float64)])
        shift_first_layer(csd, "mlp.0", s_crit)
        out["critic_state_dict"] = csd
    for k in ("optimizer_state_dict", "estimator_optimizer_state_dict"):
        out.pop(k, None)
    out["xt_default_pose_shift"] = {"from": args.src_pose, "to": args.dst_pose, "source": str(src),
                                    "d_new": d_new.tolist()}

    # Check: same joint targets on the same robot state (mirror on and off).
    torch.manual_seed(0)
    x = torch.randn(256, a_in, dtype=torch.float64)
    x_new = x + s_actor
    for mirror in (False, True):
        a_old = _forward(old_sd, x, hist, mirror)
        a_new = _forward(sd, x_new, hist, mirror)
        scale = torch.tensor(SCALE * 4, dtype=torch.float64)
        t_old = d_old + scale * a_old
        t_new = d_new + scale * a_new
        err = (t_old - t_new).abs().max().item()
        print(f"[shift_default_pose] {args.src_pose} -> {args.dst_pose}, {hist} frames, mirror {mirror}: "
              f"max |joint target difference| on random inputs {err:.2e}")
        if err > 1e-4:
            raise SystemExit("[shift_default_pose] the shifted policy does not match the source")
    dst = Path(args.out) if args.out else src.with_name(f"{src.stem}_{args.dst_pose}{src.suffix}")
    torch.save(out, dst)
    print(f"[shift_default_pose] wrote {dst}")


if __name__ == "__main__":
    main()

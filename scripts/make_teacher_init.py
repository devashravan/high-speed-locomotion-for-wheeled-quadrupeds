"""Widen a Phase-3 estimator-actor checkpoint into a clock-teacher init.

    python scripts/make_teacher_init.py runs/p3_s5b/model_9799.pt runs/p3_s5b/teacher_init.pt

The donor actor MLP reads ``[360 actor obs | 3 velocity estimate]`` (363 in).
The teacher reads ``[360 actor obs | 3 true base_lin_vel | 4 contacts | 10
clock]`` (377 in), so the first linear layer is zero-padded on the right and
every other weight is copied: with zero clock/contact columns the teacher starts
as the donor policy fed the true velocity instead of its estimate. The
estimator sub-network and the wheel feed-forward blend are dropped (the teacher
has neither). The critic reads the donor's 414 critic columns plus the 10-d
clock (``teacher_critic`` group) and is zero-padded the same way. The
speed-curriculum state and the terrain state are carried over unchanged so a
warm start with ``XTERRA_WARM_START_CURRICULUM=1`` resumes at the donor's exam
cap.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

DONOR_IN = 363    # 360 actor obs + 3 velocity estimate
TEACHER_IN = 377  # 360 + 3 base_lin_vel + 4 foot_contact + 10 gait_clock
CRITIC_IN = 414   # stage-5 critic group
TEACHER_CRITIC_IN = CRITIC_IN + 10  # + gait_clock
_DROP_PREFIXES = ("estimator.",)
_DROP_KEYS = ("wheel_ff_alpha",)


def _widen_first_layer(sd: dict, old_in: int, new_in: int, drop: bool) -> dict:
    w = sd["mlp.0.weight"]
    if w.shape[1] != old_in:
        raise ValueError(f"first layer has {w.shape[1]} inputs, expected {old_in}")
    out = {}
    for k, v in sd.items():
        if drop and (k.startswith(_DROP_PREFIXES) or k in _DROP_KEYS):
            continue
        if k == "mlp.0.weight":
            v = torch.cat([v, v.new_zeros(v.shape[0], new_in - old_in)], dim=1)
        out[k] = v.clone()
    return out


def widen_actor_state_dict(actor_sd: dict, old_in: int = DONOR_IN, new_in: int = TEACHER_IN) -> dict:
    """Return a ``TeacherMLPModel`` state dict built from an ``EstimatorMLPModel`` one."""
    return _widen_first_layer(actor_sd, old_in, new_in, drop=True)


def widen_critic_state_dict(critic_sd: dict, old_in: int = CRITIC_IN, new_in: int = TEACHER_CRITIC_IN) -> dict:
    """Return the teacher's critic state dict: the donor critic with zero columns for the clock."""
    return _widen_first_layer(critic_sd, old_in, new_in, drop=False)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("donor", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args(argv)
    ck = torch.load(a.donor, map_location="cpu", weights_only=False)
    actor = widen_actor_state_dict(ck["actor_state_dict"])
    critic = widen_critic_state_dict(ck["critic_state_dict"])
    init = {
        "actor_state_dict": actor,
        "critic_state_dict": critic,
        "iter": 0,
        "infos": {},
        "xt_curriculum": ck.get("xt_curriculum") or {},
        "xt_terrain": ck.get("xt_terrain") or {},
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(init, a.out)
    print(f"actor first layer {tuple(ck['actor_state_dict']['mlp.0.weight'].shape)} -> {tuple(actor['mlp.0.weight'].shape)}")
    print(f"critic first layer {tuple(ck['critic_state_dict']['mlp.0.weight'].shape)} -> {tuple(critic['mlp.0.weight'].shape)}")
    print(f"dropped {sorted(set(ck['actor_state_dict']) - set(actor))}")
    scalars = {k: float(v) for k, v in init["xt_curriculum"].items()
               if isinstance(v, (int, float)) or (torch.is_tensor(v) and v.ndim == 0)}
    print(f"curriculum scalars: {scalars}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

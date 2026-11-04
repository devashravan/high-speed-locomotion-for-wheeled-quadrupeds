"""Offline checks for the Phase4 teacher-student models (no simulator needed).

    python scripts/test_phase4_models.py [--donor runs/p3_s3/model_7299.pt]

1. A TeacherModel warm-started from a Phase3 EstimatorMLPModel checkpoint
   outputs EXACTLY the Phase3 actions (its latent columns start at zero).
2. A StudentModel initialised from that teacher does too, at a longer history.
3. The student's TorchScript export matches its eager forward and keeps the
   deploy contract (flat 60 x history vector in, 16 actions out).
4. The action mirror is an involution and swaps/negates the right joints.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from tensordict import TensorDict

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from xterra_loco.mjlab.rl.estimator import EstimatorMLPModel  # noqa: E402
from xterra_loco.mjlab.rl.symmetry import mirror_actions  # noqa: E402
from xterra_loco.mjlab.rl.teacher_student import (  # noqa: E402
    StudentModel,
    TeacherModel,
    newest_frames_index,
)

DIST = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar", "std_range": (1e-6, 0.5)}
CRITIC_DIM, PRIV_DIM = 414, 18


def _obs(n: int, hist: int) -> TensorDict:
    return TensorDict({
        "actor": torch.randn(n, 60 * hist),
        "critic": torch.randn(n, CRITIC_DIM),
        "privileged": torch.randn(n, PRIV_DIM),
        "estimator_target": torch.randn(n, 3),
    }, batch_size=[n])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default=str(REPO / "runs/p3_s3/model_7299.pt"))
    ap.add_argument("--history", type=int, default=24)
    args = ap.parse_args()
    torch.manual_seed(0)
    groups = {"actor": ["actor"], "critic": ["critic"]}
    sd = torch.load(args.donor, map_location="cpu", weights_only=False)["actor_state_dict"]

    # Phase3 reference
    o6 = _obs(64, 6)
    p3 = EstimatorMLPModel(o6, groups, "actor", 16, hidden_dims=(512, 256, 128), distribution_cfg=dict(DIST))
    p3.load_state_dict(sd)
    p3.eval()
    ref = p3(o6)

    # 1. teacher warm start == Phase3
    teacher = TeacherModel(o6, groups, "actor", 16, hidden_dims=(512, 256, 128), distribution_cfg=dict(DIST))
    teacher.load_state_dict(sd, strict=True)
    teacher.eval()
    err = (teacher(o6) - ref).abs().max().item()
    assert err < 1e-5, f"teacher warm start differs from Phase3 by {err}"
    print(f"[ok] teacher warm-started from {Path(args.donor).name} reproduces Phase3 actions (max err {err:.1e})")

    # 2. student at a longer history, head copied from the teacher
    h = args.history
    oh = _obs(64, h)
    # Same newest 6 frames as o6, so the outputs are comparable.
    oh["actor"][:, newest_frames_index(h, 6)] = o6["actor"]
    student = StudentModel(oh, groups, "actor", 16, hidden_dims=(512, 256, 128), distribution_cfg=dict(DIST))
    s_sd = student.state_dict()
    for k, v in teacher.state_dict().items():
        if k.startswith(("mlp.", "estimator.", "distribution.")):
            s_sd[k] = v.clone()
    student.load_state_dict(s_sd, strict=True)
    student.eval()
    err = (student(oh) - ref).abs().max().item()
    assert err < 1e-5, f"student (zero latent columns) differs from Phase3 by {err}"
    print(f"[ok] student at history {h} with the teacher's head reproduces Phase3 actions (max err {err:.1e})")

    # 3. TorchScript export of a student with NON-zero latent weights
    with torch.no_grad():
        student.mlp[0].weight.normal_(0, 0.05)
    eager = student(oh)
    scripted = torch.jit.script(student.as_jit())
    out = scripted(oh["actor"])
    err = (out - eager).abs().max().item()
    assert out.shape == (64, 16) and err < 1e-5, f"jit export mismatch {err}"
    one = scripted(oh["actor"][:1])
    assert one.shape == (1, 16)
    print(f"[ok] student TorchScript: input {60 * h}-d, output 16, matches eager (max err {err:.1e})")

    # 4. mirror
    a = torch.randn(8, 16)
    assert torch.allclose(mirror_actions(mirror_actions(a)), a)
    m = mirror_actions(a)
    assert torch.allclose(m[:, 0], -a[:, 4]) and torch.allclose(m[:, 4], -a[:, 0]), "hip sign/swap"
    assert torch.allclose(m[:, 1:4], a[:, 5:8]) and torch.allclose(m[:, 9:12], a[:, 13:16]), "thigh/calf/wheel swap"
    print("[ok] action mirror: involution, FL<->FR / RL<->RR, hips negated")
    print("all Phase4 model checks passed")


if __name__ == "__main__":
    main()

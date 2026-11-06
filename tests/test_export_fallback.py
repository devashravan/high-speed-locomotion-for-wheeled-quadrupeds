import shutil
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

DONOR = Path("runs/p3_s5b/model_9799.pt")


@pytest.mark.skipif(not DONOR.exists(), reason="donor checkpoint absent")
def test_export_accepts_student_state_dict(tmp_path):
    from export_policy_jit import export

    ck = torch.load(DONOR, map_location="cpu", weights_only=False)
    torch.save({"student_state_dict": ck["actor_state_dict"], "teacher_state_dict": {}, "iter": 0, "infos": {}},
               tmp_path / "model_0.pt")
    shutil.copytree("runs/p3_s5b/params", tmp_path / "params")
    in_dim, diff = export(tmp_path / "model_0.pt", tmp_path / "model_0_jit.pt")
    assert (tmp_path / "model_0_jit.pt").exists() and in_dim == 360 and diff < 1e-5
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model_0.pt", "model_0_jit.pt", "params"]  # no temp file left
    # same policy as the plain actor export
    export(DONOR, tmp_path / "ref_jit.pt")
    x = torch.randn(4, 360)
    a = torch.jit.load(str(tmp_path / "model_0_jit.pt"))(x)
    b = torch.jit.load(str(tmp_path / "ref_jit.pt"))(x)
    assert torch.allclose(a, b)

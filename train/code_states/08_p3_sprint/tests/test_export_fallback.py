"""Export fallback (spec 8, review S19): a student checkpoint exports like the equivalent actor checkpoint."""
import shutil
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

DONOR = Path("runs/p3_s5b/model_9799.pt")
# The export scripts / reloads TorchScript on purpose (xTerra's loader takes it); torch deprecates the API.
pytestmark = pytest.mark.filterwarnings("ignore:`torch.jit.:DeprecationWarning")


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


@pytest.mark.skipif(not DONOR.exists(), reason="donor checkpoint absent")
def test_export_refuses_student_without_actor_section(tmp_path):
    """A student run's agent.yaml must carry an ``actor`` section (the distillation runner writes it);
    without it the rebuild would silently drop the mirror flag."""
    import yaml

    from export_policy_jit import export

    ck = torch.load(DONOR, map_location="cpu", weights_only=False)
    torch.save({"student_state_dict": ck["actor_state_dict"], "teacher_state_dict": {}, "iter": 0, "infos": {}},
               tmp_path / "model_0.pt")
    (tmp_path / "params").mkdir()
    shutil.copyfile("runs/p3_s5b/params/deploy.yaml", tmp_path / "params" / "deploy.yaml")
    with open("runs/p3_s5b/params/agent.yaml", encoding="utf-8") as f:
        agent = yaml.unsafe_load(f)
    agent["student"] = agent.pop("actor")
    with open(tmp_path / "params" / "agent.yaml", "w", encoding="utf-8") as f:
        yaml.dump(agent, f)
    with pytest.raises(SystemExit, match="actor"):
        export(tmp_path / "model_0.pt", tmp_path / "model_0_jit.pt")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model_0.pt", "params"]

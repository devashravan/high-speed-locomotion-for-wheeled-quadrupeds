"""scripts/merge_policies_dhav1w.py on small TorchScript models (no simulator)."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("merge_policies", ROOT / "scripts" / "merge_policies_dhav1w.py")
mp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mp)


class _Actor(torch.nn.Module):
    def __init__(self, width: int = 8):
        super().__init__()
        self.enc = torch.nn.Conv1d(3, 4, 2)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(4, width), torch.nn.ELU(), torch.nn.Linear(width, 2))
        self.register_buffer("frame_index", torch.arange(3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.enc(x).mean(-1))


def _save(path, seed, width=8):
    torch.manual_seed(seed)
    torch.jit.save(torch.jit.script(_Actor(width)), str(path))
    return torch.jit.load(str(path)).state_dict()


def test_merge_states_weighted_average_and_int_copy():
    a = {"w": torch.tensor([1.0, 2.0]), "i": torch.tensor([0, 1])}
    b = {"w": torch.tensor([3.0, 6.0]), "i": torch.tensor([0, 1])}
    out = mp.merge_states([a, b], [3.0, 1.0])  # normalised to 0.75 / 0.25
    assert torch.allclose(out["w"], torch.tensor([1.5, 3.0])) and torch.equal(out["i"], a["i"])


def test_merge_states_rejects_mismatch():
    a = {"w": torch.zeros(2), "i": torch.tensor([0, 1])}
    for bad in ({"w": torch.zeros(3), "i": torch.tensor([0, 1])},   # shape
                {"v": torch.zeros(2), "i": torch.tensor([0, 1])},   # keys
                {"w": torch.zeros(2), "i": torch.tensor([0, 2])}):  # int buffer differs
        try:
            mp.merge_states([a, bad], [0.5, 0.5])
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_cli_end_to_end(tmp_path=None):
    tmp = Path(tmp_path) if tmp_path else Path(__file__).resolve().parent / "_tmp_merge"
    tmp.mkdir(exist_ok=True)
    run_a, run_b = tmp / "run_a", tmp / "run_b"
    for r in (run_a, run_b):
        (r / "params").mkdir(parents=True, exist_ok=True)
    (run_a / "params" / "deploy.yaml").write_text("policy_dt: 0.02\n")
    sa, sb = _save(run_a / "model_1_jit.pt", 0), _save(run_b / "model_2_jit.pt", 1)
    out = tmp / "soups" / "m25"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "merge_policies_dhav1w.py"), "--out", str(out),
                    "--policy", str(run_a / "model_1_jit.pt"), "0.75", "--policy", str(run_b / "model_2_jit.pt"),
                    "0.25"], check=True, capture_output=True)
    m = torch.jit.load(str(out / "m25_jit.pt"))
    sm = m.state_dict()
    for k in sa:
        if sa[k].is_floating_point():
            assert torch.allclose(sm[k], 0.75 * sa[k] + 0.25 * sb[k], atol=1e-6), k
        else:
            assert torch.equal(sm[k], sa[k])
    x = torch.randn(5, 3, 6)
    assert m(x).shape == (5, 2) and torch.isfinite(m(x)).all()
    assert (out / "params" / "deploy.yaml").read_text() == "policy_dt: 0.02\n"
    meta = yaml.safe_load((out / "merge.yaml").read_text())
    assert [p["weight"] for p in meta["parents"]] == [0.75, 0.25]
    # weight 1 / 0 reproduces the first parent exactly
    subprocess.run([sys.executable, str(ROOT / "scripts" / "merge_policies_dhav1w.py"), "--out", str(tmp / "soups" / "id"),
                    "--policy", str(run_a / "model_1_jit.pt"), "1", "--policy", str(run_b / "model_2_jit.pt"), "0"],
                   check=True, capture_output=True)
    sid = torch.jit.load(str(tmp / "soups" / "id" / "id_jit.pt")).state_dict()
    assert all(torch.equal(sid[k], sa[k]) for k in sa)
    # a different architecture is refused
    _save(run_b / "model_3_jit.pt", 2, width=16)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "merge_policies_dhav1w.py"), "--out", str(tmp / "soups" / "bad"),
                        "--policy", str(run_a / "model_1_jit.pt"), "0.5", "--policy", str(run_b / "model_3_jit.pt"),
                        "0.5"], capture_output=True, text=True)
    assert r.returncode != 0 and "parent 1" in r.stderr
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)

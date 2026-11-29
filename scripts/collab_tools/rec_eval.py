"""Run teammate A's eval_scenario_dhav1w.py unchanged, but record what the policy network receives and returns at every policy
tick (plan M checks: can six frames tell a payload; does a rebuilt 12-frame history equal the evaluator's).
Usage (from ~/claude_stab/rith): rec_eval.py <the evaluator's own arguments, incl. --out DIR>
Writes DIR/policy_io.npz: X [T, 360 or 720] network input, A [T, 16] network output."""
import atexit
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import eval_scenario_dhav1w as es  # noqa: E402

OUT = sys.argv[sys.argv.index("--out") + 1]
REC = {"X": [], "A": []}
_build = es.build_runtime


class _Rec:
    def __init__(self, pol):
        self._pol = pol

    def __call__(self, x):
        y = self._pol(x)
        REC["X"].append(x.detach().cpu().numpy().reshape(-1).astype(np.float32))
        REC["A"].append(y.detach().cpu().numpy().reshape(-1).astype(np.float32))
        return y

    def __getattr__(self, k):
        return getattr(self._pol, k)


def build(*a, **k):
    rt = _build(*a, **k)
    assert rt.kind != "mlp", "rec_eval expects a TorchScript policy"
    rt.policy = _Rec(rt.policy)
    return rt


es.build_runtime = build


@atexit.register
def _save():
    if REC["X"]:
        os.makedirs(OUT, exist_ok=True)
        np.savez_compressed(os.path.join(OUT, "policy_io.npz"), X=np.asarray(REC["X"]), A=np.asarray(REC["A"]))


sys.argv = [os.path.join(os.getcwd(), "scripts", "eval_scenario_dhav1w.py")] + sys.argv[1:]
es.main()

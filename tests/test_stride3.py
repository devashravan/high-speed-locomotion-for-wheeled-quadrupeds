"""Fast checks for the highspeed_stride3 pieces (no env build, CPU only).

    python -m pytest tests/test_stride3.py -q
"""

from __future__ import annotations

import importlib.util
import types
from pathlib import Path

import mujoco
import torch
from tensordict import TensorDict

from xterra_loco.mjlab.rl.symmetric_ppo import SymmetricVelocityEstimatorPPO
from xterra_loco.mjlab.rl.symmetry import _SIGNS, mirror_actions
from xterra_loco.mjlab.rl.velocity_estimator import VelocityEstimatorMLPModel

_ROOT = Path(__file__).resolve().parents[1]


def _load_extend_history():
    spec = importlib.util.spec_from_file_location("extend_history", _ROOT / "scripts/mjlab/extend_history.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _actor(hist: int) -> VelocityEstimatorMLPModel:
    obs = TensorDict({"actor": torch.zeros(1, 60 * hist), "estimator_target": torch.zeros(1, 3)}, batch_size=[1])
    return VelocityEstimatorMLPModel(
        obs, {"actor": ["actor"]}, "actor", 16, hidden_dims=(64, 32), activation="elu",
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"},
        estimator_hidden_dims=(32, 16),
    )


def test_extend_history_keeps_the_policy():
    eh = _load_extend_history()
    torch.manual_seed(0)
    m6, m16 = _actor(6), _actor(16)
    sd = {k: v.clone() for k, v in m6.state_dict().items()}
    amap, a_old, a_new = eh.column_map(6, 16, estimator=False)
    emap, e_old, e_new = eh.column_map(6, 16, estimator=True)
    sd["mlp.0.weight"] = eh.extend_first_layer(sd["mlp.0.weight"], amap, a_old, a_new, 3)
    sd["estimator.0.weight"] = eh.extend_first_layer(sd["estimator.0.weight"], emap, e_old, e_new, 0)
    m16.load_state_dict(sd)
    x6 = torch.randn(8, a_old)
    x16 = torch.randn(8, a_new)
    x16[:, torch.tensor(amap)] = x6
    with torch.no_grad():
        a6 = m6(TensorDict({"actor": x6}, batch_size=[8]))
        a16 = m16(TensorDict({"actor": x16}, batch_size=[8]))
    assert (a6 - a16).abs().max() < 1e-5
    # The newest 6 frames of every term land at the end of that term's block.
    assert amap[0] == 10 * 3 and (a_old, a_new) == (360, 960) and (e_old, e_new) == (324, 864)


def test_mirror_actions_is_an_involution():
    a = torch.randn(5, 16)
    assert torch.allclose(mirror_actions(mirror_actions(a)), a)
    assert _SIGNS["cat_delta"] == (1.0,)


def test_hip_inward_sign_matches_hip_tuck():
    """``rewards.hip_tuck``: +q tucks a RIGHT leg under the body, -q a LEFT one."""
    xml = _ROOT / "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)

    def wheel_y(leg: str, q: float) -> float:
        mujoco.mj_resetData(m, d)
        d.qpos[m.jnt_qposadr[m.joint(f"{leg}_hip_joint").id]] = q
        mujoco.mj_forward(m, d)
        return float(d.xpos[m.body(f"{leg}_wheel").id][1])

    assert abs(wheel_y("FR", 0.3)) < abs(wheel_y("FR", 0.0))
    assert abs(wheel_y("FL", -0.3)) < abs(wheel_y("FL", 0.0))
    assert abs(wheel_y("FL", 0.3)) > abs(wheel_y("FL", 0.0))


def test_symmetry_schedule():
    sym = types.SimpleNamespace(use_data_augmentation=None, use_mirror_loss=None, mirror_loss_coeff=None)
    alg = types.SimpleNamespace(symmetry=sym, mirror_loss_coeff_max=0.5, mirror_loss_ramp=200,
                                augment_start=300, mirror_loss_coeff_hold=0.1, _sym_updates=0)
    seen = {}
    for k in (0, 100, 200, 299, 300, 1000):
        alg._sym_updates = k
        SymmetricVelocityEstimatorPPO._apply_schedule(alg)
        seen[k] = (sym.use_data_augmentation, sym.use_mirror_loss, round(sym.mirror_loss_coeff, 3))
    assert seen[0] == (False, True, 0.0)
    assert seen[100] == (False, True, 0.25)
    assert seen[200] == (False, True, 0.5) and seen[299] == (False, True, 0.5)
    assert seen[300] == (True, True, 0.1) and seen[1000] == (True, True, 0.1)

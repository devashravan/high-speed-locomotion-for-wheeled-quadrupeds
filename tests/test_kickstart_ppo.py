"""KickstartPPO (xterra_loco/mjlab/rl/kickstart_ppo.py) and the DistilA10 task (DISTIL_PROGRESS.md §4.3).

    pytest tests/test_kickstart_ppo.py -q                 (unit tests: seconds)
    pytest tests/test_kickstart_ppo.py -q -m "not slow"   (skip the env tests, ~2-4 min on CPU)

Unit tests run on synthetic observations with a small MoE actor (the helpers of test_moe_route.py) and a
scripted linear "teacher". The env tests build the real DistilA10 env on CPU.
"""

from __future__ import annotations

import copy
import os

import pytest
import torch
from tensordict import TensorDict

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from test_moe_ppo import N_ENVS, T, _FakeEnv
from test_moe_route import _o, _route_cfg
from xterra_loco.mjlab.rl.kickstart_ppo import ROUTE, KickstartPPO, linear

TEACHER_DIM = 40
WHEELS = (3, 7, 11, 15)
TASK = ("xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15"
        "SpeedUnlockTile40PrivLat12AbsCapsClearStackWheelSpeedSprint{}H12BlendXml-Dhav1w-Phase1")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A10 = os.path.join(REPO, "runs", "a10_200", "a10_200", "model_200_jit.pt")
CKPT_10800 = os.path.join(REPO, "runs", "csw_sprint_10800", "model_10800.pt")


# ------------------------------------------------------------------ helpers
@pytest.fixture(scope="module")
def teacher_path(tmp_path_factory) -> str:
    torch.manual_seed(7)
    lin = torch.nn.Linear(TEACHER_DIM, 16)
    with torch.no_grad():
        lin.weight.mul_(3.0)
        lin.bias[list(WHEELS)] = 20.0  # wheel labels far beyond the +-8 clip
    p = str(tmp_path_factory.mktemp("teacher") / "teacher_jit.pt")
    torch.jit.script(lin).save(p)
    return p


def _route_rows(n: int, seed: int) -> torch.Tensor:
    """Half the envs in A10's region (flat, no stack, 5 kg, lag 2, vx 5.5), half outside it (vx 2)."""
    r = torch.zeros(n, 7)
    r[:, ROUTE["on_terrain"]] = 1.0
    r[:, ROUTE["payload_kg"]] = 5.0
    r[:, ROUTE["lag"]] = 2.0
    r[:, ROUTE["vx"]] = 5.5
    r[n // 2:, ROUTE["vx"]] = 2.0
    return r


def _ko(seed: int) -> TensorDict:
    x = _o(seed)
    x["teacher_a10"] = x["actor"][:, -TEACHER_DIM:].clone()  # the teacher sees what the student sees (learnable)
    r = _route_rows(N_ENVS, seed)
    r[:, ROUTE["vx"]] = x["actor"][:, 15]  # the region follows the commanded speed the student observes (0-6 m/s)
    x["distill_route"] = r
    return x


def _build(teacher_path, seed=0, **alg_kw) -> KickstartPPO:
    torch.manual_seed(seed)
    cfg = _route_cfg(**alg_kw)
    cfg["algorithm"]["class_name"] = "xterra_loco.mjlab.rl.kickstart_ppo:KickstartPPO"
    cfg["algorithm"].setdefault("teacher_path", teacher_path)
    cfg["algorithm"].setdefault("upcycle_from", None)
    return KickstartPPO.construct_algorithm(_ko(0), _FakeEnv(), copy.deepcopy(cfg), "cpu")


def _rollout(alg, seed=1):
    alg.train_mode()
    g = torch.Generator().manual_seed(seed)
    obs = _ko(seed)
    with torch.inference_mode():
        for t in range(T):
            alg.act(obs)
            obs = _ko(seed * 100 + t)
            alg.process_env_step(obs, torch.randn(N_ENVS, generator=g), torch.zeros(N_ENVS), {})
        alg.compute_returns(obs)
    with torch.inference_mode():
        alg.storage.advantages[:] = 0.0  # no surrogate gradient: only the auxiliary losses move the actor


def _first_batch(alg):
    alg._kacc, alg._acc, alg._fast, alg._seen, alg._speed_acc = {}, {}, 0.0, 0, []  # update() sets these
    return next(iter(alg.storage.mini_batch_generator(1, 1)))


# ------------------------------------------------------------------ unit tests
def test_schedules():
    assert linear(0, 0.5, 0.1, 0, 1500) == 0.5 and linear(750, 0.5, 0.1, 0, 1500) == pytest.approx(0.3)
    assert linear(5000, 0.5, 0.1, 0, 1500) == 0.1
    # lambda_B holds 300 updates, then falls to its floor at 1500
    assert linear(299, 1.0, 0.1, 300, 1500) == 1.0 and linear(1500, 1.0, 0.1, 300, 1500) == pytest.approx(0.1)


def test_lambda_A_warm_up(teacher_path):
    a = _build(teacher_path, a_warmup_iters=100)
    assert a.coefs(0)[0] == 0.0 and a.coefs(50)[0] == pytest.approx(0.5 * linear(50, 0.5, 0.1, 0, 1500))
    assert a.coefs(100)[0] == pytest.approx(linear(100, 0.5, 0.1, 0, 1500)) and a.coefs(0)[1] == 1.0
    assert _build(teacher_path).coefs(0)[0] == 0.5  # default: no warm-up
    with pytest.raises(ValueError):
        _build(teacher_path, a_warmup_iters=-1)


def test_route_rules(teacher_path):
    alg = _build(teacher_path)
    r = _route_rows(8, 0)[:1].repeat(8, 1)  # all in the region
    r[1, ROUTE["on_terrain"]] = 0.0
    r[2, ROUTE["stack"]] = 0.5
    r[3, ROUTE["payload_kg"]] = 12.0
    r[4, ROUTE["lag"]] = 5.0
    r[5, ROUTE["vx"]] = 4.0
    r[6, ROUTE["vy"]] = -0.5
    r[7, ROUTE["wz"]] = 0.6
    assert alg.route(r).tolist() == [1.0, 0, 0, 0, 0, 0, 0, 0]


def test_teacher_wheel_labels_are_clipped(teacher_path):
    alg = _build(teacher_path)
    a = alg.teacher_labels(_ko(3))
    assert a[:, list(WHEELS)].abs().max() <= 8.0 + 1e-6
    assert a[:, list(WHEELS)].abs().max() == pytest.approx(8.0)  # the +20 bias saturates them
    raw = alg.teacher(_ko(3)["teacher_a10"])
    legs = [i for i in range(16) if i not in WHEELS]
    assert torch.equal(a[:, legs], raw[:, legs])


def test_bc_loss_is_zero_at_the_label_and_normalised_over_active_samples(teacher_path):  # T3, T5
    alg = _build(teacher_path)
    lab = torch.randn(10, 16)
    w = torch.tensor([1.0] * 4 + [0.0] * 6)
    assert alg.bc_loss(lab, lab, w) == 0.0
    mu = lab.clone()
    mu[4:] += 100.0  # errors only on inactive samples
    assert alg.bc_loss(mu, lab, w) == 0.0
    mu = lab + 1.0  # unit error everywhere: per sample sum_j W_j = 16 (weights 1)
    assert alg.bc_loss(mu, lab, w) == pytest.approx(16.0)
    assert alg.bc_loss(mu, lab, torch.zeros(10)) == 0.0  # no active sample: 0, not nan


def test_loss_A_uses_the_ppo_pass_mean_not_the_mirrored_one(teacher_path):  # T4
    alg = _build(teacher_path, symmetry_coef=1.0, route_coef_start=0.0, route_coef_end=0.0)
    _rollout(alg)
    alg._snapshot_retention()
    b = _first_batch(alg)
    alg.actor(b.observations, masks=b.masks, hidden_state=b.hidden_states[0], stochastic_output=True)
    mu = alg.actor.output_mean.clone()
    alg._extra_actor_loss(b)
    w_a = alg.route(b.observations["distill_route"])
    expected = alg.bc_loss(mu, alg.teacher_labels(b.observations), w_a)
    assert not torch.allclose(alg.actor.output_mean, mu)  # the mirror pass did overwrite output_mean
    assert alg._kacc["loss_A"] == pytest.approx(float(expected), rel=1e-6)
    mirrored = alg.bc_loss(alg.actor.output_mean, alg.teacher_labels(b.observations), w_a)
    assert float(mirrored) != pytest.approx(alg._kacc["loss_A"], rel=1e-6)


def test_retention_is_the_loaded_policy_and_loss_B_starts_at_zero(teacher_path):  # T6
    alg = _build(teacher_path)
    alg.load(alg.save(), None, True)
    for p, q in zip(alg.retention.parameters(), alg._raw_actor.parameters()):
        assert torch.equal(p, q) and not p.requires_grad
    _rollout(alg)
    b = _first_batch(alg)
    alg.actor(b.observations, masks=b.masks, hidden_state=b.hidden_states[0], stochastic_output=True)
    alg._extra_actor_loss(b)
    assert alg._kacc["loss_B"] == pytest.approx(0.0, abs=1e-10)


def test_training_moves_the_student_to_A10_in_its_region_and_retention_holds_the_rest(teacher_path):
    def train(b_coef):
        alg = _build(teacher_path, schedule="fixed", route_coef_start=0.0, route_coef_end=0.0,
                     a_coef_start=5.0, a_coef_end=5.0, b_coef_start=b_coef, b_coef_end=b_coef)
        alg.entropy_coef = 0.0
        alg.load(alg.save(), None, True)
        logs = []
        for it in range(30):
            torch.manual_seed(100 + it)
            _rollout(alg, seed=40 + it)
            logs.append(alg.update())
        return alg, logs

    alg, on = train(5.0)
    _, off = train(0.0)
    assert on[-1]["distil/loss_A"] < 0.5 * on[0]["distil/loss_A"]  # 120 clipped steps on a random linear teacher
    assert 0.1 < on[-1]["distil/share_A"] < 0.4  # vx >= 4.5 of U(0, 6): 25 %
    assert on[-1]["distil/loss_B"] < 0.5 * off[-1]["distil/loss_B"]  # the anchor holds the B region
    assert off[-1]["distil/lambda_B"] == 0.0 and "distil/loss_B" in off[-1]  # logged even when not applied
    assert {"distil/agree_A", "distil/lambda_A", "distil/lambda_B", "moe/route_coef"} <= set(on[-1])
    assert alg._kick_iter == 30


def test_zero_coefficients_leave_the_parent_loss(teacher_path):  # T5
    a = _build(teacher_path, seed=3, a_coef_start=0.0, a_coef_end=0.0, b_coef_start=0.0, b_coef_end=0.0)
    _rollout(a)
    a._snapshot_retention()
    b = _first_batch(a)
    a.actor(b.observations, masks=b.masks, hidden_state=b.hidden_states[0], stochastic_output=True)
    mine = a._extra_actor_loss(b)
    parent = super(KickstartPPO, a)._extra_actor_loss(b)
    assert (mine is None and parent is None) or torch.equal(mine, parent)


def test_save_load_keeps_the_schedule_and_the_original_anchor(teacher_path):  # T7
    a = _build(teacher_path, schedule="fixed")
    a.load(a.save(), None, True)
    anchor = copy.deepcopy(a.retention.state_dict())
    for it in range(3):
        _rollout(a, seed=60 + it)
        a.update()
    saved = a.save()
    assert saved["kickstart_state"]["iter"] == 3
    b = _build(teacher_path, seed=9, schedule="fixed")
    b.load(saved, None, True)
    assert b._kick_iter == 3 and b.coefs() == a.coefs()
    for k, v in anchor.items():
        assert torch.equal(b.retention.state_dict()[k], v)  # the anchor, not the trained student
    assert any(not torch.equal(b._raw_actor.state_dict()[k], v) for k, v in anchor.items())


def test_retention_only_has_no_teacher(teacher_path):
    a = _build(None)
    assert a.teacher is None
    _rollout(a)
    a.load(a.save(), None, True)
    log = a.update()
    assert "distil/loss_A" not in log and log["distil/share_A"] == 0.0 and "distil/loss_B" in log


# ------------------------------------------------------------------ task configs (no env build)
def test_task_changes_only_the_algorithm_and_adds_two_groups():  # T8 (config part), T9 (config part)
    base_env, env = load_env_cfg(TASK.format("")), load_env_cfg(TASK.format("DistilA10"))
    assert list(env.observations) == list(base_env.observations) + ["teacher_a10", "distill_route"]
    t, a = env.observations["teacher_a10"], env.observations["actor"]
    assert t.history_length == 50 and a.history_length == 12 and not t.enable_corruption
    assert list(t.terms) == list(a.terms)
    for k in a.terms:
        assert (t.terms[k].func, t.terms[k].params, t.terms[k].scale) == (a.terms[k].func, a.terms[k].params, a.terms[k].scale)
    for name in ("rewards", "terminations", "events", "curriculum", "commands", "actions"):
        assert repr(getattr(env, name)).replace(" ", "") == repr(getattr(base_env, name)).replace(" ", ""), name
    base_rl, rl, ro = (load_rl_cfg(TASK.format(s)) for s in ("", "DistilA10", "DistilRetainOnly"))
    assert rl.actor == base_rl.actor and rl.critic == base_rl.critic and rl.obs_groups == base_rl.obs_groups
    assert rl.experiment_name == base_rl.experiment_name and rl.clip_actions == base_rl.clip_actions
    assert rl.algorithm.teacher_path.endswith("model_200_jit.pt") and ro.algorithm.teacher_path is None
    assert rl.algorithm.a_warmup_iters == 100 and rl.algorithm.a_max_payload_kg == 15.5
    w = rl.algorithm.bc_action_weights
    assert len(w) == 16 and w[0:4] == w[4:8] == w[8:12] == w[12:16]


# ------------------------------------------------------------------ real env (slow)
def _env(n=4, play=False, flat_only=False, quiet=False):
    from mjlab.envs import ManagerBasedRlEnv

    cfg = load_env_cfg(TASK.format("DistilA10"), play=play)
    cfg.scene.num_envs = n
    cfg.observations["actor"].enable_corruption = False
    if flat_only:
        gen = cfg.scene.terrain.terrain_generator
        for k, st in gen.sub_terrains.items():
            st.proportion = 1.0 if k == "flat" else 0.0
    if quiet:  # nominal robot: no payload, pushes or yaw moments
        for k in list(cfg.events):
            if any(s in k for s in ("payload", "push", "yaw_moment", "base_inertia")):
                cfg.events[k] = None
    return ManagerBasedRlEnv(cfg, device="cpu")


@pytest.mark.slow
def test_teacher_group_is_the_actor_layout_at_50_frames():  # T1
    env = _env(n=4)
    obs, _ = env.reset()
    act = torch.zeros(4, 16)
    for _ in range(15):
        obs, *_ = env.step(act + 0.1 * torch.randn(4, 16))
    a, t = obs["actor"], obs["teacher_a10"]
    dims = (3, 3, 3, 16, 16, 16, 3)
    assert a.shape[1] == 12 * 60 and t.shape[1] == 50 * 60
    oa = ot = 0
    for d in dims:
        assert torch.allclose(a[:, oa: oa + 12 * d], t[:, ot + 38 * d: ot + 50 * d]), d  # newest 12 frames
        oa, ot = oa + 12 * d, ot + 50 * d
    r = obs["distill_route"]
    assert r.shape == (4, 7)
    assert torch.allclose(r[:, 4:7], env.command_manager.get_term("twist").command[:, :3])
    env.close()


@pytest.mark.slow
@pytest.mark.skipif(not os.path.isfile(A10), reason="A10 checkpoint not present")
def test_a10_drives_the_training_env():  # T2
    """A10 in the mjlab training env (measured motor, flat column, no payload or pushes) holds its evaluator speed.

    The command manager rewrites the command inside ``env.step`` (resamples, heading control, standing envs), so
    only the steps whose last 50 observed commands (A10's own command history) were all vx = 6 count."""
    n = 4
    env = _env(n=n, flat_only=True, quiet=True)
    pol = torch.jit.load(A10).eval()
    term = env.command_manager.get_term("twist")
    obs, _ = env.reset()
    held = []
    for i in range(300):  # 6 s
        cmd = torch.tensor([6.0, 0.0, 0.0])
        term.command[:, :3] = cmd
        if hasattr(term, "observed_command"):
            term.observed_command[:, :3] = cmd
        with torch.no_grad():
            a = pol(obs["teacher_a10"])
        a[:, list(WHEELS)] = a[:, list(WHEELS)].clamp(-8.0, 8.0)
        obs, _, term_, trunc, _ = env.step(a)
        assert not bool(term_.any()), f"A10 fell at step {i}"
        steady = (obs["teacher_a10"][:, :150].view(n, 50, 3)[..., 0] == 6.0).all(dim=1)
        if i >= 200:  # from 4 s: A10 reaches 90 % of 6 m/s in ~2.3 s (DISTIL_PROGRESS.md §3.1)
            held += obs["estimator_target"][steady, 0].tolist()
    env.close()
    assert len(held) >= 100, f"only {len(held)} steady samples"
    v = sum(held) / len(held)
    print(f"A10 in the training env: {v:.2f} m/s over {len(held)} steady env-steps")
    # the evaluator holds 6.17 on the nominal measured motor; here the motor scatter (torque x0.92-1.08, speed
    # x0.95-1.03), latency and friction are randomised: 5.80 and 5.95-6.30 m/s in two runs (2026-11-28). The bar is
    # above csw_sprint_10800's 5.47 held, so the labels are faster than the student.
    assert v >= 5.6


# ------------------------------------------------------------------ v2 (DISTIL_PROGRESS.md §7)
V2 = "DistilA10V2"


def test_v2_batch_reduction_and_per_term_dimension_weights(teacher_path):
    alg = _build(teacher_path, bc_reduction="batch", teacher_action_weights=(1.0,) * 15 + (0.5,),
                 retention_action_weights=(0.3,) + (1.0,) * 15)
    lab = torch.randn(10, 16)
    w = torch.tensor([1.0] * 4 + [0.0] * 6)
    mu = lab + 1.0
    assert alg.bc_loss(mu, lab, w) == pytest.approx(16.0 * 4 / 10)  # / batch, not / active
    assert alg.bc_loss(mu, lab, w, alg.bc_w_a) == pytest.approx(15.5 * 4 / 10)
    assert alg.bc_loss(mu, lab, w, alg.bc_w_b) == pytest.approx(15.3 * 4 / 10)
    assert alg.bc_loss(mu, lab, torch.zeros(10)) == 0.0
    with pytest.raises(ValueError):
        _build(teacher_path, bc_reduction="mean")
    with pytest.raises(ValueError):
        _build(teacher_path, teacher_action_weights=(1.0,) * 15)


def test_v2_labels_are_clamped_into_the_bounds_group(teacher_path):
    alg = _build(teacher_path, label_bounds_obs_group="label_bounds")
    obs = _ko(3)
    lo, hi = -0.5 * torch.ones(N_ENVS, 16), 0.25 * torch.ones(N_ENVS, 16)
    obs["label_bounds"] = torch.cat((lo, hi), dim=1)
    a = alg.teacher_labels(obs)
    assert bool(((a >= lo - 1e-6) & (a <= hi + 1e-6)).all())
    raw = alg.teacher_raw(obs)
    inside = (raw > lo) & (raw < hi)
    assert torch.equal(a[inside], raw[inside])  # labels inside the bounds are untouched
    assert _build(teacher_path).bound_labels(obs, raw) is raw  # no group: unchanged


def test_v2_task_config():
    base_env, env = load_env_cfg(TASK.format("DistilA10")), load_env_cfg(TASK.format(V2))
    assert list(env.observations) == list(base_env.observations) + ["label_bounds"]
    assert env.observations["distill_route"].terms["route"].params["physical"] is True
    assert env.observations["actor"] == base_env.observations["actor"]  # deploy contract
    assert repr(env.actions) == repr(base_env.actions) and env.decimation == base_env.decimation
    assert "leg_torque_soft_limit" not in env.rewards
    m = env.rewards["motor_torque_margin"]
    assert m.params["soft_limit"] == 0.85 and m.params["asset_cfg"].joint_names == (".*",) and m.weight < 0
    assert {"rear_hip_inward", "front_thigh_low", "rear_thigh_high"} <= set(env.rewards)
    assert env.commands["twist"].terrain_cap_overask_frac == 0.3
    assert env.curriculum["terrain_speed_caps"].params["floors"]["uneven"] == 4.5
    assert env.events["actuator_latency"].params["default_max_lag"] == 4
    assert load_env_cfg(TASK.format(V2), play=True).commands["twist"].terrain_cap_overask_frac == \
        load_env_cfg(TASK.format("DistilA10"), play=True).commands["twist"].terrain_cap_overask_frac
    rl, base_rl, ro = (load_rl_cfg(TASK.format(s)) for s in (V2, "DistilA10", "DistilRetainOnlyV2"))
    assert rl.actor == base_rl.actor and rl.critic == base_rl.critic and rl.obs_groups == base_rl.obs_groups
    assert rl.experiment_name == base_rl.experiment_name
    al = rl.algorithm
    assert al.bc_reduction == "batch" and al.label_bounds_obs_group == "label_bounds"
    assert (al.a_max_vy, al.a_max_wz, al.a_max_lag_steps) == (0.15, 0.15, 3)
    assert al.b_coef_start == al.b_coef_end == 1.0
    assert al.teacher_action_weights[3::4] == (0.5,) * 4 and al.retention_action_weights[0::4] == (0.3,) * 4
    assert ro.algorithm.teacher_path is None and ro.algorithm.bc_reduction == "batch"


def _v2_env(n=4, **kw):
    from mjlab.envs import ManagerBasedRlEnv

    cfg = load_env_cfg(TASK.format(V2))
    cfg.scene.num_envs = n
    cfg.observations["actor"].enable_corruption = False
    for k, v in kw.items():
        setattr(cfg, k, v)
    return ManagerBasedRlEnv(cfg, device="cpu")


@pytest.mark.slow
def test_v2_label_bounds_give_the_margin_torque():
    """A raw action at a bound, through the action map and the motor's own law, gives margin x available torque."""
    from mjlab.actuator.actuator import ActuatorCmd

    env = _v2_env(n=4)
    obs, _ = env.reset()
    for _ in range(10):
        obs, *_ = env.step(0.3 * torch.randn(4, 16))
    b = obs["label_bounds"]
    asset = env.scene["robot"]
    q, dq = asset.data.joint_pos, asset.data.joint_vel
    for side, sgn in ((b[:, 16:], 1.0), (b[:, :16], -1.0)):
        col = 0
        for name in env.action_manager.active_terms:
            term = env.action_manager.get_term(name)
            ids = term.target_ids
            a = side[:, col: col + len(ids)]
            col += len(ids)
            tgt = a * term.scale + term.offset
            for act in asset.actuators:
                sel = [i for i, j in enumerate(ids) if int(j) in [int(x) for x in act.target_ids]]
                if not sel:
                    continue
                jid = [int(ids[i]) for i in sel]
                aid = [[int(x) for x in act.target_ids].index(j) for j in jid]
                params = {k: getattr(act, k)[:, aid] if torch.is_tensor(getattr(act, k)) and getattr(act, k).dim() == 2
                          else getattr(act, k) for k in act.param_names}
                p, v = q[:, jid], dq[:, jid]
                z = torch.zeros_like(p)
                if "velocity" in type(term).__name__.lower():
                    cmd = ActuatorCmd(position_target=p, velocity_target=tgt[:, sel], effort_target=z, pos=p, vel=v)
                else:
                    pt = tgt[:, sel] - asset.data.encoder_bias[:, jid]
                    cmd = ActuatorCmd(position_target=pt, velocity_target=z, effort_target=z, pos=p, vel=v)
                tau = type(act).control_law(params, cmd)
                big = 1e4 * sgn
                full = type(act).control_law(params, ActuatorCmd(position_target=p + big, velocity_target=v + big,
                                                                 effort_target=z, pos=p, vel=v))
                ok = full.abs() > 1e-3
                assert torch.allclose(tau[ok], 0.85 * full[ok], rtol=1e-3, atol=1e-3), (name, act)
    env.close()


@pytest.mark.slow
def test_v2_route_is_the_tile_under_the_base():
    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import tile_at

    env = _v2_env(n=8)
    obs, _ = env.reset()
    asset = env.scene["robot"]
    r = env.observation_manager.compute_group("distill_route")
    # just after reset every robot stands on its spawn tile: the tile under the base is the spawn column
    names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    exp = torch.tensor([names[int(c)] == "flat" for c in env.scene.terrain.terrain_types], dtype=torch.float32)
    assert torch.equal(r[:, ROUTE["on_terrain"]], exp)
    _row, col, on_grid = tile_at(env, asset.data.root_link_pos_w[:, :2])
    assert bool(on_grid.all()) and torch.equal(col.long(), env.scene.terrain.terrain_types.long())

    env.close()


def test_v2_posture_terms_have_the_right_sign():
    from types import SimpleNamespace as NS

    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

    names = ["RL_hip_joint", "RR_hip_joint", "FL_thigh_joint", "FR_thigh_joint"]
    q = torch.zeros(3, 4)
    cmd = torch.tensor([[2.0, 0, 0], [2.0, 0, 0], [0.0, 0, 0]])
    asset = NS(joint_names=names, data=NS(joint_pos=q))
    env = NS(scene={"robot": asset}, device="cpu", command_manager=NS(get_command=lambda _: cmd))
    hips, thighs = SceneEntityCfg("robot", joint_ids=[0, 1]), SceneEntityCfg("robot", joint_ids=[2, 3])
    q[0, :2] = torch.tensor([-0.2, 0.2])  # left foot and right foot both inward by 0.2
    q[1, :2] = torch.tensor([0.2, -0.2])  # both outward
    q[2, :2] = torch.tensor([-0.2, 0.2])  # inward but standing
    assert torch.allclose(xr.hip_inward(env, max_inward=0.03, asset_cfg=hips), torch.tensor([0.17 ** 2, 0.0, 0.0]))
    q[:, 2:] = torch.tensor([0.25, 0.65])  # one front thigh 0.2 under the band, one inside it
    assert torch.allclose(xr.joint_band(env, lower=0.45, asset_cfg=thighs), torch.tensor([0.02, 0.02, 0.0]))
    assert torch.allclose(xr.joint_band(env, upper=0.45, asset_cfg=thighs), torch.tensor([0.02, 0.02, 0.0]))

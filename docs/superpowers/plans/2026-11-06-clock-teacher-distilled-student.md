# Clock Teacher → Distilled Student Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a gait-clock-conditioned teacher (trot / bound / gallop) widened from model_9799, probe which gait is fastest and cheapest, and distil the winner into the unchanged 360 → 16 blind student.

**Architecture:** A new `GaitClockCommand` term keeps per-env phases in the env; a `"teacher"` obs group (actor layout + privileged velocity, contacts, clock) feeds a mirror-equivariant `TeacherMLPModel` trained by stock PPO with a `clock_gait` reward. rsl_rl's `Distillation` is subclassed (`MixedDistillation`: β-mixed rollouts + estimator loss) and run by `XTerraDistillationRunner`, which loads the teacher and 9799-initialised student and keeps all our save/deploy/jit behaviour.

**Tech Stack:** mjlab (ManagerBasedRlEnv, CommandTerm, ContactSensor), rsl_rl 5.x (`MLPModel`, `PPO`, `Distillation`, `RolloutStorage`), torch, pytest.

**Spec:** `docs/superpowers/specs/2026-11-06-clock-teacher-distilled-student-design.md`

## Global Constraints

- Branch `soumil_old`. Commit only when Soumil says so: every "Commit" step below means *propose the message, commit on their yes*.
- Do not edit xTerra's eval code (`scripts/eval_*`, `scripts/sim2sim_mujoco_dhav1w.py`, `scripts/test_suite_dhav1w.py`) or the `"actor"` / `"critic"` / `"estimator_target"` obs groups. The student's deploy contract (360-d, 6 frames, term-major, 16 actions) is unchanged.
- Laptop python: `.venv/Scripts/python.exe` (Windows, Git Bash). Cluster: conda env `dhav`, jobs via `sbatch` only.
- Leg order everywhere: FL, FR, RL, RR (contact sensor `wheels_ground_contact`, `estimator._LEG_PERM`).
- Gait table (swing duty = fraction of the cycle a leg is planned airborne):
  `trot` offsets (0, 0.5, 0.5, 0), duty (0.40, 0.50); `bound` (0, 0, 0.5, 0.5), duty (0.35, 0.45); `gallop` (0, 0.1, 0.6, 0.5), duty (0.30, 0.40); f range (2.5, 4.0) Hz for all. Clock on iff |twist vx| ≥ `v_on` = 3.2.
- Clock output, 10 columns: `[sin FL, cos FL, sin FR, cos FR, sin RL, cos RL, sin RR, cos RR, duty, f/4]`, all zero when off. Control dt = `env.step_dt` = 0.02 s.
- `clock_gait`: σ = 25 N, weight 1.0; contact threshold for `phase_lock` 10 N; gated by `speed_gate(v0=3.2, v1=4.2)`.
- Distillation: lr 1e-3, MSE, 1 epoch, `gradient_length` 8, `beta_iters` 300, `estimator_coef` 1.0, `max_grad_norm` 1.0.

## Review Focus

1. Clock off → all ten columns zero → `atan2(0, 0) = 0` would read as "phase 0 = planned stance" and pay force. `clock_gait` must return 0 wherever `duty == 0` (Task 3 test `test_clock_gait_is_zero_when_clock_off`).
2. A teacher obs group whose term order or history drifts from `TEACHER_TERMS` loads 9799's widened weights onto the wrong columns silently (Task 5 `check_teacher_layout`, Task 4 cfg test).
3. The distillation label must be the teacher's deterministic action even while the student acts stochastically; a stochastic label makes the MSE target noise (Task 9 `test_label_is_teacher_deterministic`).
4. `scripts/export_policy_jit.py` on a distillation checkpoint (`student_state_dict`, no `actor_state_dict`) must export the student, not KeyError (Task 10 test).
5. Curriculum restore from a 2048-env donor into a 64-env smoke run must skip per-env vectors and keep the scalar cap (existing `_restore_curriculum` behaviour; pinned by Task 6 step 6: the smoke run's first logged `Curriculum/speed_levels/speed_cap_x` equals the donor's, and the run does not abort).

---

### Task 1: Test scaffolding

**Files:**
- Create: `tests/__init__.py` (empty), `tests/conftest.py`
- Modify: nothing else

**Interfaces:**
- Produces:
  - `tests/conftest.py::stub_env(num_envs, twist_vx, contact_force=None, clock=None)` → `types.SimpleNamespace` with `num_envs`, `device="cpu"`, `step_dt=0.02`, `command_manager.get_command(name)` returning `twist` `[B,3]` or `gait_clock` `[B,10]`, and `scene[name].data.force` `[B,4,3]` / `.found` `[B,4]` when `contact_force` is given.
  - `tests/conftest.py::make_clock(offsets, phase, duty, f=3.0) -> Tensor[1,10]`: one clock row in the Global-Constraints layout, `phi_i = (phase + offsets[i]) % 1`.

- [ ] **Step 1: Install pytest into the venv**

Run: `.venv/Scripts/python.exe -m pip install "pytest>=8.0"`
Expected: `Successfully installed pytest-8.x`

- [ ] **Step 2: Write `tests/conftest.py` with `stub_env` as specified above** (a plain function, also exposed as a fixture factory).

- [ ] **Step 3: Run the empty suite**

Run: `.venv/Scripts/python.exe -m pytest tests -q`
Expected: `no tests ran`

- [ ] **Step 4: Commit** — `test: add pytest scaffolding and env stub`

---

### Task 2: `GaitClockCommand`

**Files:**
- Modify: `xterra_loco/mjlab/tasks/velocity/mdp/commands.py` (append after `UniformBasePoseCommandCfg`)
- Test: `tests/test_gait_clock.py`

**Interfaces:**
- Produces:
  - `GAIT_TABLE: dict[str, GaitRow]`, `GaitRow(offsets: tuple[float,float,float,float], duty: tuple[float,float], freq: tuple[float,float])` (frozen dataclass).
  - `GaitClockCommandCfg(CommandTermCfg)`: `gaits: dict[str, GaitRow] = GAIT_TABLE`, `mode: Literal["sample","fixed"] = "sample"`, `fixed: tuple[str, float, float] = ("bound", 3.0, 0.4)`, `v_on: float = 3.2`, `twist_name: str = "twist"`, `contact_sensor_name: str = "wheels_ground_contact"`, `contact_threshold: float = 10.0`, `resampling_time_range=(1e9, 1e9)`; `build(env) -> GaitClockCommand`.
  - `GaitClockCommand(CommandTerm)`: `command -> Tensor[B,10]`; `set_fixed(gait: str, freq: float, duty: float) -> None` (switches mode to fixed and re-samples every env); attributes `phase [B]`, `freq [B]`, `duty [B]`, `gait_idx [B] (long)`, `offsets [B,4]`; `gait_names: tuple[str, ...]` (sorted table keys); `on -> Tensor[B] bool` (|twist vx| ≥ v_on, read every step).
  - metrics: `phase_lock` (fraction of the four legs whose `(|F| > contact_threshold)` matches planned stance; only counted while `on`), `frac_<gait>` per gait.

- [ ] **Step 1: Write the failing tests**

```python
def test_phase_advances_and_wraps(stub_env):
    env = stub_env(2, twist_vx=5.0); cfg = GaitClockCommandCfg(mode="fixed", fixed=("bound", 2.5, 0.4))
    term = cfg.build(env); term._resample_command(torch.arange(2)); term.phase[:] = 0.99
    term._update_command()
    assert torch.allclose(term.phase, torch.full((2,), 0.04), atol=1e-6)   # 0.99 + 2.5*0.02 wraps

def test_command_layout_and_offsets(stub_env):
    env = stub_env(1, twist_vx=5.0); term = GaitClockCommandCfg(mode="fixed", fixed=("gallop", 3.0, 0.35)).build(env)
    term._resample_command(torch.arange(1)); term.phase[:] = 0.0; term._update_command()
    c = term.command[0]; phi = (0.06 + torch.tensor([0, 0.1, 0.6, 0.5])) % 1.0
    assert torch.allclose(c[0:8:2], torch.sin(2*math.pi*phi), atol=1e-5)
    assert torch.allclose(c[1:8:2], torch.cos(2*math.pi*phi), atol=1e-5)
    assert c[8] == 0.35 and c[9] == 0.75

def test_zero_when_below_v_on(stub_env):
    env = stub_env(1, twist_vx=1.0); term = GaitClockCommandCfg(mode="fixed").build(env)
    term._resample_command(torch.arange(1)); term._update_command()
    assert torch.count_nonzero(term.command) == 0 and not bool(term.on[0])

def test_sample_mode_draws_within_table(stub_env):
    env = stub_env(512, twist_vx=5.0); term = GaitClockCommandCfg(mode="sample").build(env)
    term._resample_command(torch.arange(512))
    assert set(term.gait_idx.tolist()) == {0, 1, 2}
    assert term.freq.min() >= 2.5 and term.freq.max() <= 4.0
    for g, i in zip(term.gait_names, range(3)):
        lo, hi = GAIT_TABLE[g].duty; d = term.duty[term.gait_idx == i]
        assert d.min() >= lo and d.max() <= hi

def test_phase_lock_metric(stub_env):
    # bound at phase 0: FL, FR planned stance; RL, RR planned swing (offset 0.5, duty 0.4 → swing when frac ≥ 0.6)
    F = torch.zeros(1, 4, 3); F[0, :2, 2] = 50.0
    env = stub_env(1, twist_vx=5.0, contact_force=F); term = GaitClockCommandCfg(mode="fixed", fixed=("bound", 3.0, 0.4)).build(env)
    term._resample_command(torch.arange(1)); term.phase[:] = 0.0; term._update_metrics()
    assert float(term.metrics["phase_lock"][0]) == 1.0
```

- [ ] **Step 2: Run them**

Run: `.venv/Scripts/python.exe -m pytest tests/test_gait_clock.py -v`
Expected: FAIL, `ImportError: cannot import name 'GaitClockCommandCfg'`

- [ ] **Step 3: Implement `GaitRow`, `GAIT_TABLE`, `GaitClockCommand`, `GaitClockCommandCfg` in `commands.py`**

Follow `UniformBasePoseCommand`'s pattern (`__init__`, `command` property, `_resample_command`, `_update_command`, `_update_metrics`, `__str__`). Planned stance for leg i: `frac(phase + offsets[:, i]) < 1 − duty`. `on` reads `self._env.command_manager.get_command(cfg.twist_name)[:, 0].abs() >= cfg.v_on`. `set_fixed` sets `cfg.mode`/`cfg.fixed` and calls `_resample_command(all)`.

- [ ] **Step 4: Run the tests**

Run: `.venv/Scripts/python.exe -m pytest tests/test_gait_clock.py -v`
Expected: 5 PASS

- [ ] **Step 5: Commit** — `feat(mdp): GaitClockCommand with trot/bound/gallop table`

---

### Task 3: `clock_gait` reward

**Files:**
- Modify: `xterra_loco/mjlab/tasks/velocity/mdp/rewards.py` (next to `bound_gait`, ~line 2619)
- Test: `tests/test_clock_gait.py`

**Interfaces:**
- Consumes: clock command layout (Task 2), `speed_gate(env, command_name, v0, v1)` (exists, line 2572).
- Produces: `clock_gait(env, sensor_name: str, clock_name: str = "gait_clock", command_name: str = "twist", v0: float = 3.2, v1: float = 4.2, sigma: float = 25.0) -> Tensor[B]`; `planned_stance(clock: Tensor[B,10]) -> Tensor[B,4] bool` (helper, reused by the probe).

- [ ] **Step 1: Write the failing tests**

```python
from tests.conftest import make_clock as _clock

def test_perfect_bound_pattern_scores_one(stub_env):
    F = torch.zeros(1, 4, 3); F[0, :2, 2] = 100.0            # front pair down, rear pair up
    env = stub_env(1, twist_vx=5.0, contact_force=F, clock=_clock((0, 0, .5, .5), 0.0, 0.4))
    assert clock_gait(env, "wheels_ground_contact").item() == pytest.approx(1.0, abs=0.02)

def test_inverted_pattern_scores_zero(stub_env):
    F = torch.zeros(1, 4, 3); F[0, 2:, 2] = 100.0
    env = stub_env(1, twist_vx=5.0, contact_force=F, clock=_clock((0, 0, .5, .5), 0.0, 0.4))
    assert clock_gait(env, "wheels_ground_contact").item() == pytest.approx(0.0, abs=0.02)

def test_gated_off_below_speed(stub_env):
    F = torch.zeros(1, 4, 3); F[0, :2, 2] = 100.0
    env = stub_env(1, twist_vx=2.0, contact_force=F, clock=_clock((0, 0, .5, .5), 0.0, 0.4))
    assert clock_gait(env, "wheels_ground_contact").item() == 0.0

def test_clock_gait_is_zero_when_clock_off(stub_env):
    F = torch.zeros(1, 4, 3); F[0, :, 2] = 100.0
    env = stub_env(1, twist_vx=5.0, contact_force=F, clock=torch.zeros(1, 10))
    assert clock_gait(env, "wheels_ground_contact").item() == 0.0

def test_planned_stance_gallop():
    assert planned_stance(_clock((0, .1, .6, .5), 0.0, 0.35))[0].tolist() == [True, True, True, True]
    assert planned_stance(_clock((0, .1, .6, .5), 0.3, 0.35))[0].tolist() == [True, True, False, False]
```

- [ ] **Step 2: Run them** — Expected: FAIL, `ImportError: clock_gait`

- [ ] **Step 3: Implement `planned_stance` and `clock_gait`** — phase from `atan2(sin, cos) / 2π mod 1`; `off = duty == 0` masks the result to 0; force magnitude `F = norm(force, dim=-1)`; per-leg score `stance*: 1 − exp(−F²/σ²)`, `swing*: exp(−F²/σ²)`; mean over legs × `speed_gate`.

- [ ] **Step 4: Run the tests** — Expected: 5 PASS

- [ ] **Step 5: Commit** — `feat(mdp): clock_gait reward (clock-locked contact pattern)`

---

### Task 4: Teacher env cfg and task registration

**Files:**
- Modify: `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py` (append), `config/dhav1w/__init__.py`
- Test: `tests/test_teacher_env_cfg.py`

**Interfaces:**
- Consumes: `GaitClockCommandCfg` (Task 2), `xr.clock_gait` (Task 3), `dhav1w_phase3_env_cfg(play, stage=5)`.
- Produces: `dhav1w_phase3_teacher_env_cfg(play: bool = False, clock_mode: str = "sample", fixed: tuple[str, float, float] = ("bound", 3.0, 0.4), energy_relax: float = 1.0) -> ManagerBasedRlEnvCfg`; `energy_relax` overrides stage 5's `_speed_relax(R, "energy_eff", 1.0)` (1.0 = bonus fully off at speed, 0.5 = half survives — the spec's §G energy pass). Task id `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Teacher` is registered in Task 6 with `energy_relax=float(os.environ.get("XT_TEACHER_ENERGY_RELAX", "1.0"))`; here only the env function + test.
  - `"teacher"` group: `ObservationGroupCfg(terms={<the 7 actor terms, copied from cfg.observations["actor"].terms with history_length=6 set per term>, "base_lin_vel": builtin_sensor robot/imu_lin_vel, "foot_contact": mdp.foot_contact wheels_ground_contact, "gait_clock": generated_commands("gait_clock")}, concatenate_terms=True, enable_corruption=True, history_length=None)`; every term `clip=(-100, 100)`; the three extra terms `history_length=0`.
  - `cfg.commands["gait_clock"] = GaitClockCommandCfg(mode=clock_mode, fixed=fixed)`.
  - `R.pop("bound_gait")`; `R["clock_gait"] = RewardTermCfg(func=xr.clock_gait, weight=1.0, params={"sensor_name": "wheels_ground_contact", "v0": _SPEED_V0, "v1": _SPEED_V1})`.

- [ ] **Step 1: Write the failing tests**

```python
def test_teacher_group_layout():
    cfg = dhav1w_phase3_teacher_env_cfg()
    names = list(cfg.observations["teacher"].terms)
    assert names == ["command", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions",
                     "pose_commands", "base_lin_vel", "foot_contact", "gait_clock"]
    assert cfg.observations["teacher"].history_length is None
    assert [cfg.observations["teacher"].terms[n].history_length for n in names] == [6]*7 + [0]*3
    assert list(cfg.observations["actor"].terms) == names[:7]      # actor untouched

def test_teacher_rewards_and_command():
    cfg = dhav1w_phase3_teacher_env_cfg()
    assert "bound_gait" not in cfg.rewards and cfg.rewards["clock_gait"].weight == 1.0
    assert cfg.commands["gait_clock"].mode == "sample"
    assert dhav1w_phase3_teacher_env_cfg(play=True, clock_mode="fixed", fixed=("trot", 3.5, 0.45)).commands["gait_clock"].fixed == ("trot", 3.5, 0.45)

def test_energy_relax_param():
    assert dhav1w_phase3_teacher_env_cfg().rewards["energy_eff"].params["speed_relax"] == 1.0
    assert dhav1w_phase3_teacher_env_cfg(energy_relax=0.5).rewards["energy_eff"].params["speed_relax"] == 0.5
```

- [ ] **Step 2: Run them** — Expected: FAIL, `ImportError`

- [ ] **Step 3: Implement `dhav1w_phase3_teacher_env_cfg`** (copy the actor terms with `dataclasses.replace(term, history_length=6)`; `pose_commands` is appended last to the actor group by `phase1_env_cfg.py:416`, so the seven names in the test are the real ones). Check how `_speed_relax` stores its factor (`speed_relax` param on the term vs a wrapper) and read it the same way in the test.

- [ ] **Step 4: Run the tests** — Expected: 3 PASS

- [ ] **Step 5: Commit** — `feat(dhav1w): teacher env cfg (teacher obs group, gait clock, clock_gait)`

---

### Task 5: `TeacherMLPModel` and teacher mirror maps

**Files:**
- Create: `xterra_loco/mjlab/rl/teacher.py`
- Test: `tests/test_teacher_model.py`

**Interfaces:**
- Consumes: `estimator.ACTOR_TERMS`, `estimator.mirror_maps(360)`, `estimator._LEG_PERM/_LEG_SIGN`, `rsl_rl.models.MLPModel`.
- Produces:
  - `TEACHER_TERMS: tuple[tuple[str, int, int], ...]` = `ACTOR_TERMS` rows as `(name, dim, 6)` + `("base_lin_vel", 3, 1), ("foot_contact", 4, 1), ("gait_clock", 10, 1)`; `TEACHER_OBS_DIM = 377`.
  - `teacher_mirror_maps() -> (obs_idx[377] long, obs_sgn[377], act_idx[16], act_sgn[16])`: first 360 from `mirror_maps(360)`; `base_lin_vel` sign `(1, −1, 1)`; `foot_contact` perm `(1, 0, 3, 2)`; `gait_clock` perm swaps the (sin, cos) pairs FL↔FR and RL↔RR, `duty`, `f` fixed, all sign +1.
  - `TeacherMLPModel(MLPModel)`: `__init__(obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization=False, distribution_cfg=None, mirror=True, **kwargs)`; `forward(obs, masks=None, hidden_state=None, stochastic_output=False)` with the same mirror averaging as `EstimatorMLPModel.forward` but `self.mlp(actor_obs)` as the mean; raises `ValueError` if `obs_dim != TEACHER_OBS_DIM`.
  - `check_teacher_layout(env, train_cfg: dict) -> None`: when `"teacher" in str(train_cfg["actor"]["class_name"])`, compare `(name, dim_total // hist)` of the env's `"teacher"` group with `TEACHER_TERMS`; raise `RuntimeError` on mismatch (mirror `XTerraOnPolicyRunner._check_estimator_layout`).

- [ ] **Step 1: Write the failing tests**

```python
from tests.conftest import make_clock as _clock

def test_mirror_is_involution():
    oi, osg, ai, asg = teacher_mirror_maps()
    x = torch.randn(377); y = (x[oi] * osg)[oi] * osg
    assert torch.allclose(x, y) and sorted(oi.tolist()) == list(range(377))

def test_mirror_maps_gallop_to_other_lead():
    row = _clock((0, .1, .6, .5), 0.2, 0.35)[0]            # helper from test_clock_gait
    x = torch.zeros(377); x[367:] = row
    oi, osg, _, _ = teacher_mirror_maps(); m = (x[oi] * osg)[367:]
    assert torch.allclose(m, _clock((.1, 0, .5, .6), 0.2, 0.35)[0], atol=1e-6)

def test_model_is_equivariant():
    obs = TensorDict({"teacher": torch.randn(8, 377)}, batch_size=[8])
    m = TeacherMLPModel(obs, {"actor": ["teacher"]}, "actor", 16, (64, 64), "elu", mirror=True)
    oi, osg, ai, asg = teacher_mirror_maps()
    a = m(obs); am = m(TensorDict({"teacher": obs["teacher"][:, oi] * osg}, batch_size=[8]))
    assert torch.allclose(am[:, ai] * asg, a, atol=1e-5)

def test_rejects_wrong_width():
    obs = TensorDict({"teacher": torch.randn(2, 370)}, batch_size=[2])
    with pytest.raises(ValueError):
        TeacherMLPModel(obs, {"actor": ["teacher"]}, "actor", 16, (64,), "elu")

def test_check_teacher_layout_rejects_drift():
    # stub env: observation_manager.active_terms["teacher"] = names, group_obs_term_dim["teacher"] = [(dim*hist,)]
    good = _layout_env([(n, d * h) for n, d, h in TEACHER_TERMS], hist6_names=[n for n, _, h in TEACHER_TERMS if h == 6])
    cfg = {"actor": {"class_name": "xterra_loco.mjlab.rl.teacher:TeacherMLPModel"}}
    check_teacher_layout(good, cfg)                                   # no raise
    bad = _layout_env([(n, d * h) for n, d, h in TEACHER_TERMS[:-1]] + [("gait_clock", 8)], hist6_names=[...])
    with pytest.raises(RuntimeError):
        check_teacher_layout(bad, cfg)
    check_teacher_layout(bad, {"actor": {"class_name": "MLPModel"}})  # not a teacher cfg: no check
```
(`_layout_env` is a local helper building the `SimpleNamespace(unwrapped=…, observation_manager=…, cfg.observations["teacher"].terms[n].history_length)` shape `check_teacher_layout` reads; `check_teacher_layout` divides each term's total by that term's own `history_length` (6 or 0 → 1), not a group value.)

- [ ] **Step 2: Run them** — Expected: FAIL, `ModuleNotFoundError: xterra_loco.mjlab.rl.teacher`

- [ ] **Step 3: Implement `rl/teacher.py`** as specified.

- [ ] **Step 4: Run the tests** — Expected: 4 PASS

- [ ] **Step 5: Commit** — `feat(rl): TeacherMLPModel with extended mirror maps`

---

### Task 6: Teacher init script, runner cfg, warm-start curriculum flag, registration

**Files:**
- Create: `scripts/make_teacher_init.py`
- Modify: `xterra_loco/mjlab/rl/runner.py` (`warm_start`, ~line 121), `config/dhav1w/rl_cfg.py` (append), `config/dhav1w/__init__.py`
- Test: `tests/test_teacher_init.py`

**Interfaces:**
- Consumes: `TeacherMLPModel`, `TEACHER_OBS_DIM` (Task 5); `EstimatorMLPModel._mean` input = `[actor 360 | v_hat 3]`; `XTerraOnPolicyRunner._restore_curriculum/_restore_terrain`.
- Produces:
  - `make_teacher_init.widen_actor_state_dict(actor_sd: dict, old_in: int = 363, new_in: int = 377) -> dict`: drops `estimator.*` and `wheel_ff_alpha`, zero-pads the first linear weight `[h, old_in] → [h, new_in]` (columns 0..old_in−1 copied), everything else copied.
  - CLI `make_teacher_init.py <donor.pt> <out.pt>` writes `{actor_state_dict: widened, critic_state_dict: donor's, iter: 0, infos: {}, xt_curriculum: donor's, xt_terrain: donor's}`.
  - `rl_cfg.TeacherModelCfg(RslRlModelCfg)`: `mirror: bool = True`, `class_name = "xterra_loco.mjlab.rl.teacher:TeacherMLPModel"`.
  - `rl_cfg.dhav1w_phase3_teacher_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg`: start from `dhav1w_phase3_ppo_runner_cfg(stage=5)`; `cfg.actor = TeacherModelCfg(hidden_dims/activation/obs_normalization/distribution_cfg copied from that actor)`; `cfg.algorithm = _PPO_CFG`-style plain `RslRlPpoAlgorithmCfg` (not `EstimatorPPO`) with the stage-5 entropy 0.003; `cfg.obs_groups = {"actor": ("teacher",), "critic": ("critic",)}`; `experiment_name = "mjlab/dhav1w_phase3_teacher"`.
  - `rl_cfg.Dhav1wTeacherRunner(Dhav1wVelocityRunner)`: `__init__` calls `check_teacher_layout(env, train_cfg)` before `super().__init__`.
  - `runner.warm_start`: after the strict load, if `os.environ.get("XTERRA_WARM_START_CURRICULUM") == "1"`, `torch.load` the donor and call `_restore_curriculum(ckpt.get("xt_curriculum") or {})` and `_restore_terrain(ckpt.get("xt_terrain") or {})`, printing `[INFO] warm start: curriculum restored`.
  - Registration: `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Teacher` with `env_cfg=dhav1w_phase3_teacher_env_cfg()`, `play_env_cfg=dhav1w_phase3_teacher_env_cfg(play=True)`, `rl_cfg=dhav1w_phase3_teacher_ppo_runner_cfg()`, `runner_cls=Dhav1wTeacherRunner`.

- [ ] **Step 1: Write the failing tests**

```python
def test_widen_pads_first_layer_only():
    sd = {"mlp.0.weight": torch.randn(64, 363), "mlp.0.bias": torch.zeros(64), "mlp.2.weight": torch.randn(16, 64),
          "estimator.0.weight": torch.randn(4, 4), "distribution.std_param": torch.ones(16)}
    out = widen_actor_state_dict(sd)
    assert out["mlp.0.weight"].shape == (64, 377) and torch.equal(out["mlp.0.weight"][:, :363], sd["mlp.0.weight"])
    assert out["mlp.0.weight"][:, 363:].abs().sum() == 0 and "estimator.0.weight" not in out
    assert torch.equal(out["distribution.std_param"], sd["distribution.std_param"])

@pytest.mark.skipif(not Path("runs/p3_s5b/model_9799.pt").exists(), reason="donor checkpoint absent")
def test_widened_teacher_reproduces_9799_action():
    sd = torch.load("runs/p3_s5b/model_9799.pt", map_location="cpu", weights_only=False)["actor_state_dict"]
    a_cfg = dataclasses.asdict(dhav1w_phase3_ppo_runner_cfg(5).actor); a_cfg.pop("class_name")
    a_obs = TensorDict({"actor": torch.randn(4, 360)}, batch_size=[4])
    actor = EstimatorMLPModel(a_obs, {"actor": ["actor"]}, "actor", 16, **a_cfg); actor.load_state_dict(sd, strict=True)
    t_cfg = {k: a_cfg[k] for k in ("hidden_dims", "activation", "obs_normalization", "distribution_cfg")}
    x = a_obs["actor"]; t_obs = TensorDict({"teacher": torch.cat([x, actor.estimate(x), torch.zeros(4, 14)], -1)}, batch_size=[4])
    teacher = TeacherMLPModel(t_obs, {"actor": ["teacher"]}, "actor", 16, mirror=True, **t_cfg)
    teacher.load_state_dict(widen_actor_state_dict(sd), strict=True)
    assert torch.allclose(teacher(t_obs), actor(a_obs), atol=1e-5)

def test_teacher_runner_cfg_shape():
    cfg = dhav1w_phase3_teacher_ppo_runner_cfg(); d = dataclasses.asdict(cfg)
    assert d["obs_groups"] == {"actor": ("teacher",), "critic": ("critic",)}
    assert "teacher:TeacherMLPModel" in d["actor"]["class_name"] and d["algorithm"]["class_name"] == "PPO"
    assert d["actor"]["hidden_dims"] == dataclasses.asdict(dhav1w_phase3_ppo_runner_cfg(5))["actor"]["hidden_dims"]
```

- [ ] **Step 2: Run them** — Expected: FAIL, `ImportError`

- [ ] **Step 3: Implement the script, cfg, runner subclass, warm-start flag, registration.**

- [ ] **Step 4: Run the tests** — Expected: 3 PASS (or 2 PASS + 1 skipped without the donor file)

- [ ] **Step 5: Produce the real init checkpoint**

Run: `.venv/Scripts/python.exe scripts/make_teacher_init.py runs/p3_s5b/model_9799.pt runs/p3_s5b/teacher_init.pt`
Expected: prints the widened first-layer shape `(…, 377)` and `wrote runs/p3_s5b/teacher_init.pt`.

- [ ] **Step 6: Teacher smoke run on the laptop (10 iterations, 64 envs)**

Run (Git Bash, repo root):
```bash
XTERRA_WARM_START=runs/p3_s5b/teacher_init.pt XTERRA_WARM_START_CURRICULUM=1 .venv/Scripts/python.exe scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Teacher --num_envs 64 --device cuda:0 --max_iterations 10 --experiment_name mjlab/dhav1w/smoke --run_name teacher_smoke --logger tensorboard --headless
```
Expected: `[INFO] warm start: actor + critic transferred`, `[INFO] warm start: curriculum restored`, `Metrics/gait_clock/phase_lock` and `Episode_Reward/clock_gait` in the console table, `model_9.pt` saved, no NaN abort.

- [ ] **Step 7: Commit** — `feat(dhav1w): teacher PPO cfg, 9799-widened init, warm-start curriculum flag`

---

### Task 7: Teacher cluster job + docs

**Files:**
- Create: `scripts/train_teacher.sh` (sbatch file, modelled on `~/hsl/train_s5.sh` on the cluster: conda `dhav`, `XT_STAGE` not needed, env vars from Task 6 step 6, 2048 envs, `--max_iterations 3500`, run_name `p3_s5c_teacher`)
- Modify: `CHANGES.md` (new section "Stage 5c — clock teacher / distilled student", the spec's §2–§4 condensed), `scripts/train_phase3.ps1` header (one example line)

- [ ] **Step 1: Write the job file and docs.**
- [ ] **Step 2: Verify the job file parses**: `bash -n scripts/train_teacher.sh` → no output.
- [ ] **Step 3: Commit** — `docs: stage 5c teacher job file and CHANGES entry`
- [ ] **Step 4: Hand to Soumil**: scp `teacher_init.pt` + pull the branch on the cluster, `sbatch`, watch `Metrics/gait_clock/phase_lock`, `Metrics/twist/sprint_v_sum / sprint_cnt`, `Episode_Reward/clock_gait` on TensorBoard port 6010. (Training itself is outside this plan's steps.)
- [ ] **Step 5: Energy pass (spec §G), after the Task 8 gate passes**: second job file `scripts/train_teacher_energy.sh` = `train_teacher.sh` with `XT_TEACHER_ENERGY_RELAX=0.5`, `--resume_from <best teacher model_N.pt>`, `--max_iterations 1000`, run_name `p3_s5c_teacher_e`; re-run the probe on its checkpoint.

---

### Task 8: Teacher probe script

**Files:**
- Create: `scripts/probe_teacher.py`
- Test: `tests/test_probe_teacher.py` (pure analysis function only)

**Interfaces:**
- Consumes: `GaitClockCommand.set_fixed`, `planned_stance` (Task 3), `load_env_cfg(task, play=True)`, `load_rl_cfg`, `load_runner_cls`, `RslRlVecEnvWrapper`, `runner.load(path, load_cfg={"actor": True}, strict=True)`, `runner.get_inference_policy()`.
- Produces:
  - `analyse(vx: Tensor[T,B], found: Tensor[T,B,4] bool, power: Tensor[T,B], dt: float, mass: float, warmup_s: float = 5.0) -> dict` with keys `mean_v, peak_v, flight_frac, strides_per_s, cot, falls` (`cot = mean(power) / (mass·9.81·mean_v)`; `strides_per_s` = front-pair touchdown onsets per second after warm-up; `falls` from the env's `fell_over` termination count passed in separately as `n_falls`).
  - CLI: `probe_teacher.py --ckpt <model.pt> [--gaits trot bound gallop] [--freqs 2.5 2.75 3.0 3.25 3.5 4.0] [--cmds 5 6] [--num-envs 32] [--duration 10] [--out analysis/probe_teacher/<run>]`; flat terrain only (all sub-terrain proportions 0 except `flat` 1.0, `curriculum=False`), twist ranges pinned to `(cmd, cmd)` x and 0 y/yaw, no pushes; one env, `set_fixed` + `env.unwrapped.reset()` per setting; power per step = the same `Σ|τ·q̇|` the `energy_cot` reward computes (copy its data access); prints a table and writes `summary.csv`; marks the row that satisfies the spec's selection rule (fastest gait, then lowest CoT within 0.15 m/s of its best).

- [ ] **Step 1: Write the failing test for `analyse`**

```python
def test_analyse_counts_strides_and_cot():
    T, B = 500, 1; dt = 0.02
    vx = torch.full((T, B), 5.0); power = torch.full((T, B), 1000.0)
    found = torch.zeros(T, B, 4, dtype=torch.bool); found[::25, :, :2] = True   # a front touchdown every 0.5 s
    r = analyse(vx, found, power, dt, mass=22.9)
    assert r["mean_v"] == pytest.approx(5.0) and r["strides_per_s"] == pytest.approx(2.0, abs=0.2)
    assert r["cot"] == pytest.approx(1000 / (22.9 * 9.81 * 5.0), rel=1e-3) and r["flight_frac"] > 0.9
```

- [ ] **Step 2: Run it** — Expected: FAIL, `ImportError`
- [ ] **Step 3: Implement `analyse` and the CLI.**
- [ ] **Step 4: Run the test** — Expected: PASS
- [ ] **Step 5: Smoke the CLI on the smoke checkpoint**: `.venv/Scripts/python.exe scripts/probe_teacher.py --ckpt logs/him_rsl_rl/mjlab/dhav1w/smoke/*teacher_smoke/model_9.pt --gaits bound --freqs 3.0 --cmds 5 --num-envs 8 --duration 3` → a one-row table and `summary.csv`.
- [ ] **Step 6: Commit** — `feat(scripts): probe_teacher — gait x frequency speed and CoT sweep`

---

### Task 9: `MixedDistillation`

**Files:**
- Create: `xterra_loco/mjlab/rl/distill.py`
- Test: `tests/test_distill.py`

**Interfaces:**
- Consumes: `rsl_rl.algorithms.Distillation`, `RolloutStorage("distillation", …)`, `EstimatorMLPModel.estimator_loss(obs)`.
- Produces: `MixedDistillation(Distillation)` with `__init__(…, beta_iters: int = 300, estimator_coef: float = 1.0, **kwargs)`; property `beta -> float` = `max(0, 1 − num_updates / beta_iters)`; `act(obs)`: `student_a = student(obs, stochastic_output=True)`, `teacher_a = teacher(obs)` (both detached), env action = `where(rand(B) < beta, teacher_a, student_a)`, `transition.privileged_actions = teacher_a`; `update()`: base behaviour loss plus `estimator_coef · student.estimator_loss(batch.observations)` when the student has `estimator_loss`; returns `{"behavior": …, "estimator": …}`. `construct_algorithm` inherited (`cfg["algorithm"]` carries the two extra keys).

- [ ] **Step 1: Write the failing tests** (tiny `MLPModel` student/teacher on a fake 8-d `"actor"` / 12-d `"teacher"` obs, 4 envs, 6 steps)

```python
def test_label_is_teacher_deterministic(alg, obs):
    alg.act(obs)
    assert torch.allclose(alg.transition.privileged_actions, alg.teacher(obs))

def test_beta_one_steps_env_with_teacher(alg, obs):
    alg.num_updates = 0           # beta = 1
    assert torch.allclose(alg.act(obs), alg.teacher(obs))

def test_beta_decays_to_zero(alg):
    alg.num_updates = 300; assert alg.beta == 0.0
    alg.num_updates = 150; assert alg.beta == pytest.approx(0.5)

def test_update_reduces_behavior_loss(alg, obs):
    first = _rollout_and_update(alg, obs, steps=6)["behavior"]
    for _ in range(20): last = _rollout_and_update(alg, obs, steps=6)["behavior"]
    assert last < first
```

- [ ] **Step 2: Run them** — Expected: FAIL, `ModuleNotFoundError`
- [ ] **Step 3: Implement `distill.py`.**
- [ ] **Step 4: Run the tests** — Expected: 4 PASS
- [ ] **Step 5: Commit** — `feat(rl): MixedDistillation (beta-mixed DAgger + estimator loss)`

---

### Task 10: Distillation runner, cfg, student task, export fallback

**Files:**
- Modify: `xterra_loco/mjlab/rl/runner.py` (append class), `config/dhav1w/rl_cfg.py` (append), `config/dhav1w/__init__.py`, `scripts/export_policy_jit.py` (state-dict key)
- Test: `tests/test_student_cfg.py`, `tests/test_export_fallback.py`

**Interfaces:**
- Consumes: `MixedDistillation` (Task 9), `TeacherModelCfg` (Task 6), `EstimatorModelCfg`, `dhav1w_phase3_teacher_env_cfg(clock_mode="fixed", fixed=…)` (Task 4).
- Produces:
  - `rl_cfg.DistillationAlgorithmCfg`: `class_name = "xterra_loco.mjlab.rl.distill:MixedDistillation"`, `num_learning_epochs=1`, `gradient_length=8`, `learning_rate=1e-3`, `max_grad_norm=1.0`, `loss_type="mse"`, `optimizer="adam"`, `beta_iters=300`, `estimator_coef=1.0`, `rnd_cfg=None`, `symmetry_cfg=None`.
  - `rl_cfg.RslRlDistillationRunnerCfg(RslRlBaseRunnerCfg)`: `class_name="DistillationRunner"`, `student: EstimatorModelCfg`, `teacher: TeacherModelCfg`, `algorithm: DistillationAlgorithmCfg`, `obs_groups = {"student": ("actor",), "teacher": ("teacher",)}`.
  - `rl_cfg.dhav1w_phase3_student_runner_cfg() -> RslRlDistillationRunnerCfg`: `student` = `dhav1w_phase3_ppo_runner_cfg(5).actor` (mirror on, estimator dims); `teacher` = `dhav1w_phase3_teacher_ppo_runner_cfg().actor`; `experiment_name = "mjlab/dhav1w_phase3_student"`, `save_interval` 50, `num_steps_per_env` 24.
  - `runner.XTerraDistillationRunner(XTerraOnPolicyRunner)`: before `super().__init__`, strip `None` `cnn_cfg`/`distribution_cfg`/rnn keys from `train_cfg["student"]` and `["teacher"]` (what `MjlabOnPolicyRunner` does for actor/critic) and run `_check_estimator_layout(env, {"actor": train_cfg["student"]})`; after it, if `XTERRA_TEACHER_CKPT` is set: `self.alg.load(torch.load(p), {"teacher": True}, strict=True)` then `_restore_curriculum/_restore_terrain` from that file; if `XTERRA_STUDENT_INIT` is set: `self.alg._raw_student.load_state_dict(torch.load(p)["actor_state_dict"], strict=True)`; `learn()` raises `ValueError("teacher not loaded")` unless `self.alg.teacher_loaded`.
  - Registration: `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Student`, env `dhav1w_phase3_teacher_env_cfg(clock_mode="fixed", fixed=_STUDENT_GAIT)` where `_STUDENT_GAIT = tuple(os.environ.get("XT_STUDENT_GAIT", "bound,3.0,0.4").split(","))` parsed to `(str, float, float)`; `runner_cls=XTerraDistillationRunner`.
  - `scripts/export_policy_jit.py`: `sd = ckpt.get("actor_state_dict") or ckpt["student_state_dict"]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_student_cfg_dict():
    d = dataclasses.asdict(dhav1w_phase3_student_runner_cfg())
    assert d["obs_groups"] == {"student": ("actor",), "teacher": ("teacher",)}
    assert d["algorithm"]["class_name"].endswith("MixedDistillation") and d["algorithm"]["rnd_cfg"] is None
    assert d["student"]["mirror"] is True and "estimator:EstimatorMLPModel" in d["student"]["class_name"]

def test_student_task_registered(monkeypatch):
    monkeypatch.setenv("XT_STUDENT_GAIT", "gallop,3.25,0.35")
    importlib.reload(xterra_loco.mjlab.tasks.velocity.config.dhav1w)   # re-registers; guard duplicates
    assert load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Student").commands["gait_clock"].fixed == ("gallop", 3.25, 0.35)

@pytest.mark.skipif(not Path("runs/p3_s5b/model_9799.pt").exists(), reason="donor checkpoint absent")
def test_export_accepts_student_state_dict(tmp_path):
    ck = torch.load("runs/p3_s5b/model_9799.pt", map_location="cpu", weights_only=False)
    torch.save({"student_state_dict": ck["actor_state_dict"], "iter": 0, "infos": {}}, tmp_path / "model_0.pt")
    shutil.copytree("runs/p3_s5b/params", tmp_path / "params")
    export(tmp_path / "model_0.pt", tmp_path / "model_0_jit.pt")        # scripts/export_policy_jit.py::export
    assert (tmp_path / "model_0_jit.pt").exists()
```

- [ ] **Step 2: Run them** — Expected: FAIL
- [ ] **Step 3: Implement cfg classes, runner, registration, export fallback.** (`register_mjlab_task` raises on a duplicate id — guard the reload in the test with `_REGISTRY.pop`, or skip the reload and construct the cfg function directly.)
- [ ] **Step 4: Run the tests** — Expected: 3 PASS
- [ ] **Step 5: Student smoke run (uses the teacher smoke checkpoint as a stand-in teacher)**

```bash
XTERRA_TEACHER_CKPT=logs/him_rsl_rl/mjlab/dhav1w/smoke/<teacher_smoke>/model_9.pt XTERRA_STUDENT_INIT=runs/p3_s5b/model_9799.pt XT_STUDENT_GAIT=bound,3.0,0.4 .venv/Scripts/python.exe scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Student --num_envs 64 --device cuda:0 --max_iterations 10 --experiment_name mjlab/dhav1w/smoke --run_name student_smoke --logger tensorboard --headless
```
Expected: console shows `Loss/behavior`, `Loss/estimator`, `model_9.pt` and `model_9_jit.pt` saved, `deploy.yaml` written with `num_one_step_obs: 60`; `.venv/Scripts/python.exe scripts/export_policy_jit.py <run>/model_9.pt` succeeds.

- [ ] **Step 6: Commit** — `feat(rl): distillation runner + student task; export reads student_state_dict`

---

### Task 11: Student cluster job, eval hand-off, docs

**Files:**
- Create: `scripts/train_student.sh` (sbatch; env vars from Task 10 step 5 with the real teacher checkpoint and the probe's `XT_STUDENT_GAIT`; 2048 envs; `--max_iterations 1500`; run_name `p3_s5c_student`)
- Modify: `CHANGES.md` (student + eval subsection), `README` section 9 table rows for the new files

- [ ] **Step 1: Write the job file and docs.** `bash -n scripts/train_student.sh` → no output.
- [ ] **Step 2: Commit** — `docs: stage 5c student job file`
- [ ] **Step 3: Hand to Soumil**: after the student trains, the unchanged battery on `model_N_jit.pt`: `scripts/top_speed.py … --cmds 4 5 6`, the 100 m dash (`%TEMP%/dash100.py`), `robust_probe.py`, `scripts/test_suite_dhav1w.py -p … --no-video --jobs 1`, `scripts/eval_obstacle_course.py -p …`, `scripts/eval_course_dhav1w.sh`. Replace criterion from the spec §I; `deploy.yaml lin_vel_x` max = measured top speed + 0.3.

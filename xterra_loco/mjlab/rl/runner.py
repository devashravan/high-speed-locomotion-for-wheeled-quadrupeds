"""Stock PPO actor-critic runner for the xTerra mjlab velocity tasks.

Replaces the former HIM / H-Infinity runners. PPO, the actor, the critic and
the rollout loop are all inherited unchanged from
``mjlab.rl.MjlabOnPolicyRunner`` -> ``rsl_rl.runners.OnPolicyRunner``. The
actor is rsl-rl's ``MLPModel`` and it consumes the env's ``actor`` obs group
verbatim: mjlab flattens each obs term's history buffer oldest->newest and
concatenates per term, so the 360-d input is TERM-MAJOR (6 frames of a 60-d
one-step obs, each term holding its own 6 frames contiguously). There is no
history permutation and no estimator.

Only three things are added on top of the stock runner:

1. ``params/deploy.yaml`` at construction, so the sim2sim driver and the eval
   suite read this run's true action, obs and gain contract instead of
   guessing it.
2. Curriculum state is carried through save/load, or a ``--resume`` silently
   restarts the speed ramp at its floor while keeping a large
   ``common_step_counter``. ``speed_from_terrain_level`` derives the forward
   cap from the fleet's terrain levels, so those levels (and each env's terrain
   column) are what gets persisted, along with any ``_xt_speed*`` attributes.
3. The organized console log block (``logging.OrganizedLogger``), a
   presentation-only class swap that leaves every TB/W&B tag untouched.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import torch
from rsl_rl.env import VecEnv

from mjlab.rl import MjlabOnPolicyRunner

from xterra_loco.deploy.mjlab_writer import dump_deploy_descriptor

# ``scripts/mjlab/train.py --warm_start <ckpt.pt>`` passes the path through this
# env var. mjlab builds runners as ``runner_cls(env, train_cfg, log_dir,
# device)`` with no route for extra arguments, so an env var is the only
# channel available.
_WARM_START_ENV = "XTERRA_WARM_START"
_RESUME_FROM_ENV = "XTERRA_RESUME_FROM"

# Weights only: a fresh optimizer, iteration 0, and no curriculum state. This
# is what separates a warm start from a resume.
_WARM_START_LOAD_CFG = {
    "actor": True,
    "critic": True,
    "optimizer": False,
    "iteration": False,
    "rnd": False,
}

# Env attributes that hold curriculum state. ``curriculums.py`` names
# everything it persists with this prefix precisely so a checkpoint can
# round-trip it without enumeration.
_CURRICULUM_PREFIXES = ("_xt_speed",)



def resample_terrain_types(num_envs: int, proportions: list[float], seed: int = 0) -> torch.Tensor:
    """``[num_envs]`` long: a terrain column per env drawn by ``proportions`` (one entry per
    column, any positive scale), with a fixed seed so a resume is reproducible. Used when a
    checkpoint's terrain grid has a different column count from the env's (Run 4 added a
    column): the env keeps its level, only its column is re-drawn."""
    p = torch.tensor(proportions, dtype=torch.float)
    if p.numel() == 0 or float(p.sum()) <= 0.0:
        raise ValueError(f"resample_terrain_types: bad proportions {proportions}")
    g = torch.Generator().manual_seed(int(seed))
    return torch.multinomial(p / p.sum(), num_envs, replacement=True, generator=g)

class XTerraOnPolicyRunner(MjlabOnPolicyRunner):
    """Stock actor-critic runner + deploy descriptor + curriculum persistence."""

    def __init__(
        self,
        env: VecEnv,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
        **kwargs,
    ) -> None:
        self._check_estimator_layout(env, train_cfg)
        self._resumed_iter: int | None = None
        super().__init__(env, train_cfg, log_dir, device, **kwargs)

        # rsl-rl's check_nan aborts the whole run on the first non-finite obs
        # (Stage 3 died at iteration 5853 with NaN in the CRITIC group only).
        # Replace non-finite values (NaN -> 0, inf -> +-100), log how many
        # envs were hit as Metrics/nonfinite_obs_envs and name the term; the
        # env's own bad_root_state termination resets the robot. Bit-identical
        # when every obs is finite. (obs_guard.py is shared with the umang branch.)
        from xterra_loco.mjlab.rl.obs_guard import guard_step, term_slices

        _om = getattr(self.env, "unwrapped", self.env).observation_manager
        self.env.step = guard_step(
            self.env.step, term_slices(_om.active_terms, _om.group_obs_term_dim)
        )

        # State-preserving class swap: construction stays upstream's and every
        # TensorBoard / W&B tag is unchanged (see logging.py).
        from xterra_loco.mjlab.rl.logging import OrganizedLogger

        self.logger.__class__ = OrganizedLogger

        # Deploy descriptor (shared deploy.yaml schema). Non-fatal: without it
        # the run simply has no deploy.yaml, and the eval suite says so.
        if log_dir is not None:
            try:
                _tc = train_cfg if isinstance(train_cfg, dict) else vars(train_cfg)
                dump_deploy_descriptor(
                    self.env.unwrapped,
                    log_dir,
                    num_one_step_obs=self._num_one_step_obs(),
                    raw_action_clip=_tc.get("clip_actions"),
                )
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] deploy.yaml not written: {e}")

        # Warm start AFTER deploy.yaml: the descriptor must describe THIS run's
        # env, not the one the donor checkpoint came from.
        warm = os.environ.get(_WARM_START_ENV)
        if warm:
            self.warm_start(warm)
        # Full resume from an arbitrary path (train.py --resume_from): weights,
        # optimizer, iteration counter, common_step_counter and curriculum.
        resume_from = os.environ.get(_RESUME_FROM_ENV)
        if resume_from:
            print(f"[INFO] full resume from {resume_from}")
            self.load(resume_from)

    # ----------------------------------------------------------- warm start
    def warm_start(self, path: str) -> None:
        """Transfer actor + critic weights from another run, then train fresh.

        A warm start is NOT a resume. Only the two networks cross over; the
        optimizer, the iteration counter, ``common_step_counter`` and the
        curriculum all begin at zero, so every schedule in the new task runs
        its full length against the donated policy.

        The point is staged training: converge something easy, then raise one
        difficulty at a time, each stage starting from a policy that already
        knows how to stand and roll. Each stage spends its gradient on the new
        difficulty instead of rediscovering locomotion.

        The donor must have the SAME observation and action widths. Loading is
        strict, so a mismatch raises here rather than silently half-loading a
        network -- a partially transferred policy is worse than a fresh one.
        """
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] --warm_start: no such checkpoint: {path}")

        print(f"[INFO] warm start from {path}")
        try:
            self.load(path, load_cfg=dict(_WARM_START_LOAD_CFG), strict=True)
        except (RuntimeError, KeyError) as e:
            raise SystemExit(
                f"[ERROR] --warm_start: {path} does not fit this task's "
                f"networks.\n        {e}\n"
                "        Warm start requires identical observation and action "
                "widths. Check that the donor run used the same obs terms, "
                "history length and action space."
            ) from e

        # `MjlabOnPolicyRunner.load` restores `common_step_counter` from the
        # checkpoint's infos regardless of load_cfg, which is right for a
        # resume and wrong here: it would start every iteration-keyed schedule
        # mid-way through. Reset both counters so this run starts at zero.
        self.current_learning_iteration = 0
        uenv = getattr(self.env, "unwrapped", self.env)
        if hasattr(uenv, "common_step_counter"):
            uenv.common_step_counter = 0

        print(
            "[INFO] warm start: actor + critic transferred; optimizer, "
            "iteration counter and curriculum start fresh"
        )

    def _unfreeze_std(self) -> None:
        """A checkpointed std above THIS run's cap would get zero gradient for the whole run
        (``std_param.clamp``); pull it inside the range (see ``std_unfreeze``)."""
        from xterra_loco.mjlab.rl.std_unfreeze import unfreeze_clamped_std

        alg = getattr(self, "alg", None)
        actor = getattr(alg, "_raw_actor", None) or getattr(alg, "actor", None)
        dist = getattr(actor, "distribution", None)
        if dist is None or not hasattr(dist, "std_range"):
            return
        moved = unfreeze_clamped_std(dist, optimizer=getattr(alg, "optimizer", None))
        if moved:
            print(f"[INFO] std unfreeze: {len(moved)} action dims {moved} were above the "
                  f"std cap {dist.std_range[1]:g} (zero gradient); set to 0.9 x cap")

    # ------------------------------------------------------------ estimator
    @staticmethod
    def _check_estimator_layout(env: VecEnv, train_cfg: dict) -> None:
        """Fail fast if the env's actor layout differs from the estimator model's.

        ``EstimatorMLPModel`` derives its internal columns from the fixed
        dhav1w actor layout (``estimator.ACTOR_TERMS``) so that nothing about
        it has to live in deploy.yaml. An obs edit that changes that layout
        must change ``ACTOR_TERMS`` too; this makes the mismatch an error.
        """
        actor_cfg = train_cfg.get("actor") if isinstance(train_cfg, dict) else None
        if not actor_cfg or "estimator" not in str(actor_cfg.get("class_name", "")):
            return
        from xterra_loco.mjlab.rl.estimator import ACTOR_TERMS

        uenv = getattr(env, "unwrapped", env)
        om = uenv.observation_manager
        hist = int(getattr(uenv.cfg.observations["actor"], "history_length", None) or 1)
        got = []
        for name, dims in zip(om.active_terms["actor"], om.group_obs_term_dim["actor"]):
            n = 1
            for d in dims if isinstance(dims, (tuple, list)) else (dims,):
                n *= int(d)
            got.append((name, n // hist))
        if tuple(got) != tuple(ACTOR_TERMS):
            raise RuntimeError(
                "actor obs layout does not match estimator.ACTOR_TERMS:\n"
                f"  env:   {got}\n  model: {list(ACTOR_TERMS)}"
            )

    # ------------------------------------------------------------------ obs
    def _num_one_step_obs(self) -> int:
        """Width of ONE frame of the actor group (360 / 6 = 60 for dhav1w).

        Derived from the env rather than pinned, so an obs-term edit cannot
        leave deploy.yaml describing a stale frame width.
        """
        uenv = getattr(self.env, "unwrapped", self.env)
        group_cfg = uenv.cfg.observations["actor"]
        history = int(getattr(group_cfg, "history_length", None) or 1)
        total = 0
        for dims in uenv.observation_manager.group_obs_term_dim["actor"]:
            n = 1
            for d in dims if isinstance(dims, (tuple, list)) else (dims,):
                n *= int(d)
            total += n
        if total % history:
            raise RuntimeError(
                f"actor obs group dim {total} is not divisible by "
                f"history_length={history} — non-uniform history is unsupported."
            )
        return total // history

    # ----------------------------------------------------------- curriculum
    def _curriculum_state(self) -> dict:
        """The env's curriculum attributes, CPU-side and JSON/torch-saveable.

        Tensors with ndim > 1 are skipped: nothing the curriculum owns is wider
        than per-env, so a 2-D attribute is someone else's buffer.
        """
        uenv = getattr(self.env, "unwrapped", self.env)
        return {
            k: (v.detach().cpu() if torch.is_tensor(v) else v)
            for k, v in vars(uenv).items()
            if k.startswith(_CURRICULUM_PREFIXES)
            and (not torch.is_tensor(v) or v.ndim <= 1)
        }

    def _restore_curriculum(self, xt: dict, rebase_clock: bool = False) -> None:
        """Restore ``_xt_speed*`` env attributes from a checkpoint.

        ``rebase_clock``: the donor's ``_xt_speed_last_change`` is in ITS step units. A run that
        starts from another run's curriculum at ``common_step_counter`` 0 (the distillation
        student from model_9799) would otherwise keep the exam frozen for the donor's whole step
        count (``speed_from_tracking`` moves the cap only once ``common_step_counter -
        _xt_speed_last_change >= cooldown``). A true resume restores the counter too and keeps it.
        """
        uenv = getattr(self.env, "unwrapped", self.env)
        skipped = []
        for k, v in xt.items():
            if torch.is_tensor(v) and v.ndim == 1:
                # Per-env buffer (e.g. ``_xt_speed_cap_vec_x``): only valid at
                # the same fleet size, so drop it when --num_envs changed.
                if v.shape[0] != uenv.num_envs:
                    skipped.append(k)
                    continue
                v = v.to(self.device)
            elif torch.is_tensor(v):
                v = v.to(self.device)
            setattr(uenv, k, v)
        if rebase_clock and "_xt_speed_last_change" in xt:
            uenv._xt_speed_last_change = int(getattr(uenv, "common_step_counter", 0))
            xt = {**xt, "_xt_speed_last_change": uenv._xt_speed_last_change}
        shown = {
            k: (
                float(v)
                if torch.is_tensor(v) and v.ndim == 0
                else f"<tensor{tuple(v.shape)}>"
                if torch.is_tensor(v)
                else v
            )
            for k, v in xt.items()
            if k not in skipped
        }
        print(f"[INFO] restored speed-curriculum state: {shown}")
        if skipped:
            print(
                "[WARN] curriculum per-env buffers dropped (num_envs changed): "
                f"{skipped}"
            )

    def _terrain_state(self) -> dict:
        """Per-env terrain level and column, for curriculum-mode terrains."""
        uenv = getattr(self.env, "unwrapped", self.env)
        terrain = getattr(getattr(uenv, "scene", None), "terrain", None)
        if terrain is None or getattr(terrain, "terrain_origins", None) is None:
            return {}
        return {
            "terrain_levels": terrain.terrain_levels.detach().cpu(),
            "terrain_types": terrain.terrain_types.detach().cpu(),
            "num_cols": int(terrain.terrain_origins.shape[1]),
        }

    def _restore_terrain(self, state: dict) -> None:   # noqa: C901
        uenv = getattr(self.env, "unwrapped", self.env)
        terrain = getattr(getattr(uenv, "scene", None), "terrain", None)
        if terrain is None or getattr(terrain, "terrain_origins", None) is None:
            return
        if not uenv.cfg.curriculum:  # play/eval: no curriculum to resume
            return
        levels = state["terrain_levels"]
        types = state["terrain_types"]
        if levels.shape[0] != uenv.num_envs:
            print(
                "[WARN] terrain levels not restored (num_envs changed "
                f"{levels.shape[0]} -> {uenv.num_envs}); the speed curriculum "
                "restarts from its floor."
            )
            return
        num_rows, num_cols = terrain.terrain_origins.shape[:2]
        # Old checkpoints carry no column count: infer it from the column ids.
        saved_cols = int(state.get("num_cols", int(types.max()) + 1))
        if saved_cols != num_cols:
            # The old column ids would leave any new column empty (Run 4 added "bars"), so
            # every env keeps its LEVEL (its place in the difficulty curriculum) and draws a
            # new column by the current spawn proportions. The speed-curriculum state is
            # restored separately and is kept.
            gen = uenv.cfg.scene.terrain.terrain_generator
            props = [float(s.proportion) for s in gen.sub_terrains.values()]
            types = resample_terrain_types(levels.shape[0], props)
            print(
                f"[WARN] terrain grid columns changed ({saved_cols} -> {num_cols}); "
                "terrain levels kept, columns re-drawn by the new proportions."
            )
        if int(levels.max()) >= num_rows or int(types.max()) >= num_cols:
            print("[WARN] terrain levels not restored: terrain grid changed.")
            return
        terrain.terrain_levels[:] = levels.to(terrain.terrain_levels.device)
        terrain.terrain_types[:] = types.to(terrain.terrain_types.device)
        terrain.env_origins[:] = terrain.terrain_origins[
            terrain.terrain_levels, terrain.terrain_types
        ]
        # Re-derive the speed cap now, not at the next reset, so the first
        # resumed rollouts are not sampled from the floor.
        term = uenv.cfg.curriculum.get("speed_levels")
        cap = None
        if term is not None:
            # No env finished an episode here: pass an empty id set so a
            # tracking-gated curriculum does not pool half-run episodes.
            no_ids = torch.zeros(0, dtype=torch.long, device=uenv.device)
            out = term.func(uenv, no_ids, **term.params)
            cap = float(out["speed_cap_x"]) if isinstance(out, dict) else None
        print(
            "[INFO] restored terrain curriculum: mean level "
            f"{float(levels.float().mean()):.2f}"
            + (f", speed cap {cap:.2f} m/s" if cap is not None else "")
        )

    # ----------------------------------------------------------- checkpoint
    def save(self, path: str, infos=None) -> None:
        # Resuming at a multiple of save_interval makes rsl_rl save
        # ``model_<N>.pt`` again after ONE update at the adaptive-LR floor. Such
        # a checkpoint is not the policy that earned the number: the 06:12 resume
        # of Stage 2 saved one (3.02 -> 2.58 m/s deterministic), the next resume
        # picked it up as "newest", and training collapsed for ~80 iterations
        # (falls 0 -> 95 %), while the same settings from the original
        # ``model_4600`` trained cleanly. Keep the original file instead.
        stem = os.path.splitext(os.path.basename(path))[0]
        if self._resumed_iter is not None and stem == f"model_{self._resumed_iter}":
            print(f"[INFO] not re-saving {stem}.pt right after resuming at iteration "
                  f"{self._resumed_iter}; the next save is model_{self._resumed_iter + self.cfg['save_interval']}.pt")
            return
        super().save(path, infos)
        self._export_jit(path)
        xt = self._curriculum_state()
        terrain = self._terrain_state()
        if not xt and not terrain:
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if xt:
            ckpt["xt_curriculum"] = xt
        if terrain:
            ckpt["xt_terrain"] = terrain
        torch.save(ckpt, path)

    def _export_jit(self, ckpt_path: str) -> None:
        """Write ``model_<N>_jit.pt`` next to ``model_<N>.pt``.

        xTerra's evaluator rebuilds only plain MLPs from a state dict; any other
        actor (our estimator model) must be submitted as TorchScript, which
        their loader accepts directly. The jit file takes the flat actor
        vector from deploy.yaml and returns the 16 actions, so it is what goes
        to ``submission/final.pt``. Non-fatal: a failed export leaves the
        state-dict checkpoint untouched and says so.
        """
        stem = os.path.splitext(os.path.basename(ckpt_path))[0]
        try:
            self.export_policy_to_jit(os.path.dirname(ckpt_path), f"{stem}_jit.pt")
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] TorchScript export failed for {ckpt_path}: {exc}")

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location: str | None = None,
    ) -> dict:
        infos = super().load(path, load_cfg, strict, map_location)
        self._unfreeze_std()
        # Only a true resume restores the curriculum; a policy-only warm start
        # (``iteration`` off) must start the ramp from the cfg floor.
        if load_cfg is not None and not load_cfg.get("iteration", True):
            return infos
        self._resumed_iter = int(self.current_learning_iteration)
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        xt = loaded.get("xt_curriculum") or {}
        if xt:
            self._restore_curriculum(xt)
        terrain = loaded.get("xt_terrain") or {}
        if terrain:
            self._restore_terrain(terrain)
        return infos


# ------------------------------------------------------------- distillation
_TEACHER_CKPT_ENV = "XTERRA_TEACHER_CKPT"
_LOW_TEACHER_CKPT_ENV = "XTERRA_LOW_TEACHER_CKPT"
_STUDENT_INIT_ENV = "XTERRA_STUDENT_INIT"
_REPO = Path(__file__).resolve().parents[3]
DEFAULT_LOW_TEACHER_CKPT = _REPO / "runs" / "p3_s5b" / "model_9799.pt"
"""model_9799: the low-speed labeller and the student's initial weights (spec 8)."""
STUDENT_INIT_STD = 0.1


class XTerraDistillationRunner(XTerraOnPolicyRunner):
    """rsl_rl distillation (``distill.MixedDistillation``) with the xTerra runner's save /
    deploy.yaml / jit export / curriculum persistence (spec 8).

    ``train_cfg`` carries ``student`` / ``teacher`` model cfgs instead of ``actor`` / ``critic``.
    On a fresh start:

    - the TG labeller's weights come from ``XTERRA_TEACHER_CKPT`` (a TG teacher PPO checkpoint's
      ``actor_state_dict``, strict); no default;
    - the low-speed labeller from ``XTERRA_LOW_TEACHER_CKPT`` (``actor_state_dict``, strict;
      default ``runs/p3_s5b/model_9799.pt``);
    - the student from ``XTERRA_STUDENT_INIT`` (``actor_state_dict`` or ``student_state_dict``,
      strict; default model_9799), then ``distribution.std_param.fill_(0.1)`` (the strict load
      copies 9799's std), and the speed / terrain curriculum of that checkpoint (same stage-5 env;
      the exam clock rebased to this run's step 0).

    ``--resume_from`` (``XTERRA_RESUME_FROM``) restores student, both labellers, optimizer, beta and
    curriculum from a student checkpoint and ignores all three variables (reloading them would
    restart from model_9799 on a resumed Adam state). The TG labeller is bound to the env here.
    ``learn`` refuses to run unless both labellers are loaded.
    """

    def __init__(
        self,
        env: VecEnv,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
        **kwargs,
    ) -> None:
        for key in ("student", "teacher"):
            if key in train_cfg:
                for opt in ("cnn_cfg", "distribution_cfg"):
                    if train_cfg[key].get(opt) is None:
                        train_cfg[key].pop(opt, None)
                if train_cfg[key].get("rnn_type") is None:
                    for opt in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
                        train_cfg[key].pop(opt, None)
        if os.environ.get(_WARM_START_ENV):
            raise SystemExit(
                f"[ERROR] {_WARM_START_ENV} / --warm_start is not supported for distillation: "
                f"set {_STUDENT_INIT_ENV} (student weights) or use --resume_from (student checkpoint)"
            )
        # The student IS the deploy actor: same layout contract as the PPO runs.
        self._check_estimator_layout(env, {"actor": train_cfg["student"]})
        student_cfg = copy.deepcopy(train_cfg["student"])  # construct_algorithm pops class_name
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        if log_dir is not None:
            self._write_actor_alias(log_dir, student_cfg)

        uenv = getattr(self.env, "unwrapped", self.env)
        self.alg._raw_teacher.bind_env(uenv)

        teacher, low, student = self._init_sources()
        if teacher:
            ckpt = self._load_ckpt(teacher, _TEACHER_CKPT_ENV)
            if "actor_state_dict" not in ckpt:
                raise SystemExit(f"[ERROR] {_TEACHER_CKPT_ENV}: {teacher} has no actor_state_dict "
                                 "(expected a TG teacher PPO checkpoint)")
            self.alg.load({"actor_state_dict": ckpt["actor_state_dict"]}, {"teacher": True}, strict=True)
            print(f"[INFO] TG labeller loaded from {teacher}")
        if low:
            ckpt = self._load_ckpt(low, _LOW_TEACHER_CKPT_ENV)
            if "actor_state_dict" not in ckpt:
                raise SystemExit(f"[ERROR] {_LOW_TEACHER_CKPT_ENV}: {low} has no actor_state_dict")
            self.alg.load_low_teacher(ckpt["actor_state_dict"], strict=True)
            print(f"[INFO] low-speed labeller loaded from {low}")
        if student:
            ckpt = self._load_ckpt(student, _STUDENT_INIT_ENV)
            sd = ckpt.get("actor_state_dict") or ckpt.get("student_state_dict")
            if sd is None:
                raise SystemExit(f"[ERROR] {_STUDENT_INIT_ENV}: {student} has neither actor_state_dict "
                                 "nor student_state_dict")
            self.alg._raw_student.load_state_dict(sd, strict=True)
            with torch.no_grad():
                self.alg._raw_student.distribution.std_param.fill_(STUDENT_INIT_STD)
            print(f"[INFO] student initialised from {student}; std reset to {STUDENT_INIT_STD}")
            xt = ckpt.get("xt_curriculum") or {}
            if xt:
                self._restore_curriculum(xt, rebase_clock=True)
            terrain = ckpt.get("xt_terrain") or {}
            if terrain:
                self._restore_terrain(terrain)

    def _load_ckpt(self, path: str, var: str) -> dict:
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] {var}: no such checkpoint: {path}")
        return torch.load(path, map_location=self.device, weights_only=False)

    @staticmethod
    def _init_sources() -> tuple[str | None, str | None, str | None]:
        """(TG teacher ckpt, low labeller ckpt, student init) from the env, or all None on a full
        resume (``XTERRA_RESUME_FROM`` already restored all of them)."""
        if os.environ.get(_RESUME_FROM_ENV):
            if any(os.environ.get(v) for v in (_TEACHER_CKPT_ENV, _LOW_TEACHER_CKPT_ENV, _STUDENT_INIT_ENV)):
                print(f"[INFO] {_RESUME_FROM_ENV} set: ignoring {_TEACHER_CKPT_ENV} / "
                      f"{_LOW_TEACHER_CKPT_ENV} / {_STUDENT_INIT_ENV}")
            return None, None, None
        return (
            os.environ.get(_TEACHER_CKPT_ENV) or None,
            os.environ.get(_LOW_TEACHER_CKPT_ENV) or str(DEFAULT_LOW_TEACHER_CKPT),
            os.environ.get(_STUDENT_INIT_ENV) or str(DEFAULT_LOW_TEACHER_CKPT),
        )

    @staticmethod
    def _write_actor_alias(log_dir: str, student_cfg: dict) -> None:
        """Add an ``actor`` section (= the student cfg) to ``params/agent.yaml``.

        The student is the deploy actor, and every consumer of a run's agent.yaml (the sim2sim
        rebuild behind ``export_policy_jit.py``, the submission's agent.yaml) reads ``actor``:
        without it a mirrored student would be rebuilt un-mirrored.
        """
        path = Path(log_dir) / "params" / "agent.yaml"
        if not path.exists():
            return
        try:
            import yaml
            from mjlab.utils.os import dump_yaml

            with open(path, encoding="utf-8") as f:
                agent = yaml.unsafe_load(f) or {}
            if "actor" not in agent:
                agent["actor"] = student_cfg
                dump_yaml(path, agent)
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] could not add the actor section to {path}: {e}")

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        if not getattr(self.alg, "teacher_loaded", False):
            raise ValueError(f"TG labeller not loaded: set {_TEACHER_CKPT_ENV}=<TG teacher model_N.pt> "
                             "(or --resume_from a student checkpoint)")
        if not getattr(self.alg, "low_teacher_loaded", False):
            raise ValueError(f"low-speed labeller not loaded: set {_LOW_TEACHER_CKPT_ENV} (default "
                             f"{DEFAULT_LOW_TEACHER_CKPT}) or --resume_from a student checkpoint")
        if not self.alg._raw_teacher.bound:
            raise ValueError("TG labeller is not bound to the env")
        super().learn(num_learning_iterations, init_at_random_ep_len)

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

import os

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

# Actor obs terms the velocity estimator must NOT see: given the command it
# would learn "velocity ~= command" and be wrong exactly when tracking fails.
_ESTIMATOR_EXCLUDED_TERMS = frozenset({"command", "pose_commands"})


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
        estimator_spec = self._inject_estimator_slices(env, train_cfg)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)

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
                    estimator=estimator_spec,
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

    # ------------------------------------------------------------ estimator
    @staticmethod
    def _inject_estimator_slices(env: VecEnv, train_cfg: dict) -> dict | None:
        """Fill ``estimator_input_slices`` for an estimator actor; return its spec.

        The estimator reads the actor's own (term-major) obs vector minus the
        command terms. The slices are derived from the env's obs layout here,
        so an obs edit cannot leave the model reading the wrong columns.
        """
        actor_cfg = train_cfg.get("actor") if isinstance(train_cfg, dict) else None
        if not actor_cfg or "estimator" not in str(actor_cfg.get("class_name", "")):
            return None
        uenv = getattr(env, "unwrapped", env)
        om = uenv.observation_manager
        slices, start = [], 0
        for name, dims in zip(om.active_terms["actor"], om.group_obs_term_dim["actor"]):
            n = 1
            for d in dims if isinstance(dims, (tuple, list)) else (dims,):
                n *= int(d)
            if name not in _ESTIMATOR_EXCLUDED_TERMS:
                if slices and slices[-1][1] == start:
                    slices[-1] = (slices[-1][0], start + n)
                else:
                    slices.append((start, start + n))
            start += n
        actor_cfg["estimator_input_slices"] = [list(s) for s in slices]
        wheel_ff = XTerraOnPolicyRunner._inject_wheel_ff(uenv, actor_cfg)
        return {
            "input_slices": [list(s) for s in slices],
            "input_dim": sum(b - a for a, b in slices),
            "hidden_dims": list(actor_cfg.get("estimator_hidden_dims", ())),
            "activation": actor_cfg.get("estimator_activation", "elu"),
            "output": "base_lin_vel_b",
            "excluded_terms": sorted(_ESTIMATOR_EXCLUDED_TERMS),
            "wheel_feedforward": wheel_ff,
        }

    @staticmethod
    def _inject_wheel_ff(uenv, actor_cfg: dict) -> dict | None:
        """Complete ``actor_cfg["wheel_ff"]`` with columns from the env layout.

        cmd_cols: newest frame of the actor's ``command`` term (vx, wz); the
        actor vector is term-major with each term's frames oldest-first.
        wheel_cols: action indices of the ``Vel_*`` action terms; side = +1 for
        right wheels (y < 0), -1 for left, from the joint name prefix.
        """
        ff = actor_cfg.get("wheel_ff")
        if not ff:
            return None
        ff = dict(ff)
        om = uenv.observation_manager
        group_cfg = uenv.cfg.observations["actor"]
        hist = int(getattr(group_cfg, "history_length", None) or 1)
        start = 0
        for name, dims in zip(om.active_terms["actor"], om.group_obs_term_dim["actor"]):
            n = 1
            for d in dims if isinstance(dims, (tuple, list)) else (dims,):
                n *= int(d)
            if name == "command":
                per = n // hist
                newest = start + (hist - 1) * per
                ff["cmd_cols"] = [newest + 0, newest + 2]
                break
            start += n
        else:
            raise RuntimeError("wheel_ff: no 'command' term in the actor obs group.")
        am = uenv.action_manager
        cols, side, col = [], [], 0
        for tname in am.active_terms:
            dim = int(am.action_term_dim[am.active_terms.index(tname)])
            if tname.startswith("Vel_"):
                cols.append(col)
                side.append(1.0 if tname.endswith(("FR", "RR")) else -1.0)
            col += dim
        ff["wheel_cols"], ff["side"] = cols, side
        actor_cfg["wheel_ff"] = ff
        return ff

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

    def _restore_curriculum(self, xt: dict) -> None:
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

    def _restore_terrain(self, state: dict) -> None:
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
            # Restoring the old column ids would leave any new column empty, so
            # keep the freshly sampled columns and restart levels at 0. The
            # speed-curriculum state is restored separately and is kept.
            print(
                f"[WARN] terrain grid columns changed ({saved_cols} -> {num_cols}); "
                "terrain levels restart at 0, speed cap kept."
            )
            return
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
        super().save(path, infos)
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

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location: str | None = None,
    ) -> dict:
        infos = super().load(path, load_cfg, strict, map_location)
        # Only a true resume restores the curriculum; a policy-only warm start
        # (``iteration`` off) must start the ramp from the cfg floor.
        if load_cfg is not None and not load_cfg.get("iteration", True):
            return infos
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        xt = loaded.get("xt_curriculum") or {}
        if xt:
            self._restore_curriculum(xt)
        terrain = loaded.get("xt_terrain") or {}
        if terrain:
            self._restore_terrain(terrain)
        return infos

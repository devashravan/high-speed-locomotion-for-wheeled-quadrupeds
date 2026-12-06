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
2. The speed curriculum state (the env's ``_xt_speed*`` attributes) is
   carried through save/load, or a ``--resume`` silently restarts the speed
   ramp at its floor while keeping a large ``common_step_counter``.
3. The organized console log block (``logging.OrganizedLogger``), a
   presentation-only class swap that leaves every TB/W&B tag untouched.
"""

from __future__ import annotations

import os
import tempfile

import torch
from rsl_rl.env import VecEnv

from mjlab.rl import MjlabOnPolicyRunner

from xterra_loco.mjlab.rl.arch.moe.deploy_writer import dump_deploy_descriptor

# ``scripts/mjlab/train.py --warm_start <ckpt.pt>`` passes the path through this
# env var. mjlab builds runners as ``runner_cls(env, train_cfg, log_dir,
# device)`` with no route for extra arguments, so an env var is the only
# channel available.
_WARM_START_ENV = "XTERRA_WARM_START"
# Set by train.py when --learning_rate is given: keep it on a resume / warm start.
_LR_OVERRIDE_ENV = "XTERRA_LR_OVERRIDE"
_ADAPTIVE_LR_FLOOR = 1e-5  # rsl-rl PPO's adaptive-schedule minimum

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
# Saved with every checkpoint and restored on --resume: the speed exam and, since M.35, the stacked-disturbance
# curriculum (``env._xt_stack`` level and window, ``env._xt_stack_scale`` per env), which used to restart at its
# first intensity on every resume (csw_sprint: 0.7 -> 0.3, stuck at 0.4).
_CURRICULUM_PREFIXES = ("_xt_speed", "_xt_stack")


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
        super().__init__(env, train_cfg, log_dir, device, **kwargs)

        # State-preserving class swap: construction stays upstream's and every
        # TensorBoard / W&B tag is unchanged (see logging.py).
        from xterra_loco.mjlab.rl.arch.moe.logging import OrganizedLogger

        self.logger.__class__ = OrganizedLogger

        # rsl-rl's check_nan aborts the whole run on the first non-finite obs
        # (runs have died with NaN in the CRITIC group only). Replace
        # non-finite values (NaN -> 0, inf -> +-100), log how many envs were
        # hit as Metrics/nonfinite_obs_envs and name the term; the env's own
        # bad_root_state termination resets the robot. Bit-identical when
        # every obs is finite.
        from xterra_loco.mjlab.rl.arch.moe.obs_guard import guard_step, term_slices

        _om = self.env.unwrapped.observation_manager
        self.env.step = guard_step(
            self.env.step, term_slices(_om.active_terms, _om.group_obs_term_dim)
        )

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
                raise SystemExit(f"[ERROR] deploy.yaml not written: {e}")

        # Warm start AFTER deploy.yaml: the descriptor must describe THIS run's
        # env, not the one the donor checkpoint came from.
        warm = os.environ.get(_WARM_START_ENV)
        if warm:
            self.warm_start(warm)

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
        print(f"[INFO] restored curriculum state: {shown}")
        if skipped:
            print(
                "[WARN] curriculum per-env buffers dropped (num_envs changed): "
                f"{skipped}"
            )

    # ----------------------------------------------------------- checkpoint
    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        xt = self._curriculum_state()
        if not xt:
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ckpt["xt_curriculum"] = xt
        torch.save(ckpt, path)

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location: str | None = None,
    ) -> dict:
        infos = super().load(path, load_cfg, strict, map_location)
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        self._restore_learning_rate(loaded)
        # Only a true resume restores the curriculum; a policy-only warm start
        # (``iteration`` off) must start the ramp from the cfg floor.
        if load_cfg is not None and not load_cfg.get("iteration", True):
            return infos
        xt = loaded.get("xt_curriculum") or {}
        if xt:
            self._restore_curriculum(xt)
        return infos

    def _restore_learning_rate(self, loaded: dict) -> None:
        """Start the adaptive learning rate where the checkpoint's run left it.

        rsl-rl keeps the adaptive LR only on the algorithm, so a resume or warm
        start began again at the cfg's ``learning_rate`` (1e-3) while trained
        runs sit near the 1e-5 floor. The first update then took ~10 minibatch
        steps 10-100x larger than the policy had seen (KL ~140 on model_44000
        resumed onto its own task, 0.025 when started at its own LR) and the
        policy needed hundreds of iterations to recover. The LR of the last
        step before the save is in the optimizer state's param groups; a
        checkpoint without one starts at the floor. The schedule still raises
        it within a few minibatches when the KL is small. ``--learning_rate``
        on the command line (``XTERRA_LR_OVERRIDE``) keeps the given value.
        """
        alg = self.alg
        if getattr(alg, "schedule", None) != "adaptive" or getattr(alg, "desired_kl", None) is None:
            return
        if os.environ.get(_LR_OVERRIDE_ENV):
            lr, src = float(alg.learning_rate), "--learning_rate; the checkpoint's is not used"
        else:
            groups = (loaded.get("optimizer_state_dict") or {}).get("param_groups") or []
            saved = groups[0].get("lr") if groups else None
            if saved is not None:
                lr, src = float(saved), "checkpoint"
            else:
                lr, src = min(float(alg.learning_rate), _ADAPTIVE_LR_FLOOR), "adaptive floor: checkpoint has no optimizer LR"
        alg.learning_rate = lr
        for g in alg.optimizer.param_groups:  # a loaded optimizer state brings its own lr: match it
            g["lr"] = lr
        print(f"[INFO] adaptive learning rate starts at {lr:.3g} ({src})")


class XTerraVpiesRunner(XTerraOnPolicyRunner):
    """XTerra runner for the VPIES actor (``xterra_loco/mjlab/rl/vpies.py``).

    Adds a startup check that the model's term layout matches the env's actor
    group, and writes a TorchScript deployment policy next to every checkpoint
    as ``model_<N>_jit.pt``. The eval scripts rebuild only plain MLPs from
    state dicts, so the jit file is what they and sim2sim load for this actor.
    """

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None,
                 device: str = "cpu", **kwargs) -> None:
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        self._check_actor_layout()

    def _check_actor_layout(self) -> None:
        actor = self.alg.get_policy()
        uenv = getattr(self.env, "unwrapped", self.env)
        group_cfg = uenv.cfg.observations["actor"]
        history = int(getattr(group_cfg, "history_length", None) or 1)
        if history != actor.history_long:
            raise SystemExit(
                f"[ERROR] env actor history_length={history} != model history_long={actor.history_long}"
            )
        env_dims = []
        for dims in uenv.observation_manager.group_obs_term_dim["actor"]:
            n = 1
            for d in dims if isinstance(dims, (tuple, list)) else (dims,):
                n *= int(d)
            env_dims.append(n // history)
        if tuple(env_dims) != tuple(actor.term_dims):
            raise SystemExit(
                f"[ERROR] env actor per-frame term dims {env_dims} != model term_dims {list(actor.term_dims)}"
            )
        print(f"[INFO] VPIES actor layout OK: {history} frames x {sum(env_dims)} ({env_dims}), term-major")

    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        stem = os.path.splitext(os.path.basename(path))[0]
        try:
            self.export_policy_to_jit(os.path.dirname(path), f"{stem}_jit.pt")
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] VPIES jit export failed for {path}: {e}")



class TerrainCurriculumMixin:
    """Per-env terrain levels and columns carried through save/load.

    The base runner persists only the speed-curriculum state, so without this a
    ``--resume`` puts every robot back on terrain row 0. Mixed in before
    :class:`XTerraOnPolicyRunner`; the runner calls :meth:`_save_terrain` after
    writing a checkpoint and :meth:`_load_terrain` on a true resume only (a warm
    start restarts the curriculum).
    """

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
            "names": self._terrain_names(),
        }

    # True: a checkpoint saved without column names (before they were stored)
    # cannot be matched to this grid, so its levels are not restored. Set by a
    # task whose columns differ from its donor's with the same column count.
    require_terrain_names: bool = False

    def _terrain_names(self) -> list[str] | None:
        uenv = getattr(self.env, "unwrapped", self.env)
        terrain_cfg = getattr(getattr(uenv.cfg, "scene", None), "terrain", None)
        gen = getattr(terrain_cfg, "terrain_generator", None)
        return list(gen.sub_terrains) if gen is not None else None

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
        saved_names, names = state.get("names"), self._terrain_names()
        if saved_names is not None and names is not None and list(saved_names) != names:
            # Columns added, removed or renamed (e.g. a new 'bars' column): keep each env's freshly sampled column
            # and give it a level earned on the SAME-NAMED column of the checkpoint, so a resume does not put the
            # whole fleet back on row 0 (M.25's first runs restarted at mean level 0.4 instead of ~13).
            levels, types = self._remap_levels_by_name(terrain, levels, types, list(saved_names), names, num_rows)
        elif saved_names is None and self.require_terrain_names:
            # Same column count does not mean the same columns: levels earned on
            # one terrain would be put on another.
            print(
                f"[WARN] terrain columns changed ({saved_names or 'unnamed'} -> {names}); "
                "terrain levels restart at 0, speed cap kept."
            )
            return
        # Old checkpoints carry no column count: infer it from the column ids (after a remap the ids are this grid's).
        saved_cols = num_cols if (saved_names is not None and names is not None and list(saved_names) != names) \
            else int(state.get("num_cols", int(types.max()) + 1))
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

    @staticmethod
    def _remap_levels_by_name(terrain, levels, types, saved_names, names, num_rows):
        """Levels for this grid from a checkpoint whose columns differ: every env keeps the column it was just
        sampled on; if that column's name existed in the checkpoint, its level is drawn from the levels the
        checkpoint's envs held on that column (so the spread is kept), clamped to this grid's rows. Envs on a column
        the checkpoint did not have (new terrain) keep their fresh level (row 0 .. max_init). Returns (levels,
        types) as CPU tensors in this grid's column ids."""
        new_types = terrain.terrain_types.detach().cpu().long()
        new_levels = terrain.terrain_levels.detach().cpu().long().clone()
        old_levels, old_types = levels.cpu().long(), types.cpu().long()
        g = torch.Generator().manual_seed(0)
        kept, fresh = [], []
        for j, name in enumerate(names):
            envs = (new_types == j).nonzero(as_tuple=True)[0]
            if envs.numel() == 0:
                continue
            if name not in saved_names:
                fresh.append(name)
                continue
            pool = old_levels[old_types == saved_names.index(name)]
            if pool.numel() == 0:
                fresh.append(name)
                continue
            pick = torch.randint(0, pool.numel(), (envs.numel(),), generator=g)
            new_levels[envs] = pool[pick].clamp(max=num_rows - 1)
            kept.append(f"{name} {float(pool.float().mean()):.1f}")
        print(f"[INFO] terrain columns changed ({saved_names} -> {names}): levels carried over by column name "
              f"({', '.join(kept)}); new columns start fresh: {fresh or 'none'}")
        return new_levels, new_types

    def _save_terrain(self, path: str) -> None:
        terrain = self._terrain_state()
        if not terrain:
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ckpt["xt_terrain"] = terrain
        torch.save(ckpt, path)

    def _load_terrain(self, path: str) -> None:
        terrain = torch.load(path, map_location="cpu", weights_only=False).get("xt_terrain") or {}
        if terrain:
            self._restore_terrain(terrain)
        else:
            print(f"[WARN] {os.path.basename(path)} carries no terrain levels (saved before they were "
                  "persisted): terrain levels restart at row 0; the speed cap is restored separately.")


class XTerraMoeRunner(TerrainCurriculumMixin, XTerraOnPolicyRunner):
    """XTerra runner for the Mixture-of-Experts actor (``rl/moe.py``, ``rl/moe_ppo.py``).

    On top of :class:`XTerraOnPolicyRunner`:

    * startup check that the MoE actor reads exactly the env's ``actor`` group
      and that ``speed_obs_index`` is the newest commanded vx of that group;
    * routing per terrain column wired into ``MoePPO`` (curriculum terrains);
    * a TorchScript ``model_<N>_jit.pt`` next to every checkpoint (the eval
      scripts and sim2sim rebuild only plain MLPs from state dicts);
    * ``--warm_start`` from a single-MLP donor: the donor MLP is copied into
      every expert (the policy is then exactly the donor's) and the gate keeps
      its fresh init; a MoE donor loads strictly as usual;
    * per-env terrain levels and columns carried through save/load
      (:class:`TerrainCurriculumMixin`), so a resume keeps the terrain curriculum.
    """

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None,
                 device: str = "cpu", **kwargs) -> None:
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        self._check_moe_layout()
        self._attach_terrain_columns()
        self._attach_mean_action_envs()

    # --------------------------------------------------------------- layout
    def _check_moe_layout(self) -> None:
        from xterra_loco.mjlab.rl.arch.moe.moe import MoeActor

        actor = self.alg.get_policy()
        if not isinstance(actor, MoeActor):
            raise SystemExit(f"[ERROR] XTerraMoeRunner needs a MoeActor, got {type(actor).__name__}")
        if list(actor.obs_groups) != ["actor"]:
            raise SystemExit(f"[ERROR] MoE actor/gate must read only the 'actor' group, got {actor.obs_groups}")
        uenv = getattr(self.env, "unwrapped", self.env)
        om = uenv.observation_manager
        group_cfg = uenv.cfg.observations["actor"]
        history = int(getattr(group_cfg, "history_length", None) or 1)
        offset, vx_index = 0, None
        for name, dims in zip(om.active_terms["actor"], om.group_obs_term_dim["actor"]):
            n = 1
            for d in dims if isinstance(dims, (tuple, list)) else (dims,):
                n *= int(d)
            term = group_cfg.terms[name]
            if vx_index is None and term.params.get("command_name") == "twist":
                if term.scale not in (None, 1, 1.0):
                    raise SystemExit(f"[ERROR] actor term {name!r} is scaled; speed bands assume m/s")
                vx_index = offset + (history - 1) * (n // history)  # term-major, newest frame last
            offset += n
        if offset != actor.obs_dim:
            raise SystemExit(f"[ERROR] env actor dim {offset} != MoE actor obs_dim {actor.obs_dim}")
        if actor.estimator is not None:
            # The estimator's command-free columns come from velocity_estimator.ACTOR_TERMS.
            from xterra_loco.mjlab.rl.arch.moe.velocity_estimator import ACTOR_TERMS

            got = []
            for name, dims in zip(om.active_terms["actor"], om.group_obs_term_dim["actor"]):
                n = 1
                for d in dims if isinstance(dims, (tuple, list)) else (dims,):
                    n *= int(d)
                got.append((name, n // history))
            if tuple(got) != tuple(ACTOR_TERMS):
                raise SystemExit(f"[ERROR] actor layout {got} != velocity_estimator.ACTOR_TERMS {list(ACTOR_TERMS)}")
            tgt = actor.estimator_target_group
            if tgt not in om.active_terms or sum(int(d[0]) for d in om.group_obs_term_dim[tgt]) != 3:
                raise SystemExit(f"[ERROR] MoE velocity estimator needs a 3-d '{tgt}' obs group in the env")
        if getattr(actor, "phase_estimator", None) is not None:
            from xterra_loco.mjlab.rl.arch.moe.moe import PHASE_OUTPUT_DIM

            tgt = actor.phase_target_group
            if tgt in ("actor", "critic") or tgt not in om.active_terms:
                raise SystemExit(f"[ERROR] MoE phase estimator needs its own '{tgt}' obs group in the env")
            if sum(int(d[0]) for d in om.group_obs_term_dim[tgt]) != PHASE_OUTPUT_DIM:
                raise SystemExit(f"[ERROR] '{tgt}' obs group must be {PHASE_OUTPUT_DIM}-d (mdp.gait_phase_target)")
        if actor.speed_obs_index is not None and actor.speed_obs_index != vx_index:
            raise SystemExit(
                f"[ERROR] MoE speed_obs_index={actor.speed_obs_index} but the newest commanded vx "
                f"is column {vx_index} ({history} frames, term-major)"
            )
        n_gate = sum(p.numel() for p in actor.mlp.gate.parameters())
        n_exp = sum(p.numel() for p in actor.mlp.experts[0].parameters())
        print(
            f"[INFO] MoE actor OK: input {actor.obs_dim} ({history} frames, term-major), "
            f"{actor.num_experts} experts x {n_exp:,} params, gate {n_gate:,} params, "
            f"top_k={actor.top_k}, routing={actor.routing}, speed column {actor.speed_obs_index}, "
            f"velocity estimator {'on (v_hat -> gate + experts)' if actor.estimator is not None else 'off'}, "
            f"phase estimator {'on (phase_hat -> gate + experts)' if getattr(actor, 'phase_estimator', None) is not None else 'off'}"
        )

    def _attach_terrain_columns(self) -> None:
        """Let MoePPO log routing per terrain column (curriculum mode: one column per sub-terrain)."""
        uenv = getattr(self.env, "unwrapped", self.env)
        terrain = getattr(getattr(uenv, "scene", None), "terrain", None)
        gen = getattr(getattr(uenv.cfg.scene, "terrain", None), "terrain_generator", None)
        if terrain is None or gen is None or not gen.curriculum or getattr(terrain, "terrain_types", None) is None:
            return
        self.alg.set_terrain_columns(lambda: terrain.terrain_types, list(gen.sub_terrains.keys()))

    def _attach_mean_action_envs(self) -> None:
        """Let MoePPO act with the policy mean in the speed exam's envs
        (``_xt_speed_exam_env``, kept by ``speed_from_tracking`` with ``exam_env_frac``)."""
        uenv = getattr(self.env, "unwrapped", self.env)
        self.alg.set_mean_action_envs(lambda: getattr(uenv, "_xt_speed_exam_env", None))

    # ----------------------------------------------------------- warm start
    def warm_start(self, path: str) -> None:
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] --warm_start: no such checkpoint: {path}")
        donor = torch.load(path, map_location="cpu", weights_only=False)
        actor_sd = donor.get("actor_state_dict", {})
        if any(k.startswith("mlp.gate.") for k in actor_sd):
            super().warm_start(path)  # MoE donor: strict, as for any other actor
            return
        from xterra_loco.mjlab.rl.arch.moe.moe import experts_from_single_mlp

        actor = self.alg.get_policy()
        print(f"[INFO] warm start from single-MLP donor {path}: MLP -> all {actor.num_experts} experts")
        try:
            missing, unexpected = actor.load_state_dict(
                experts_from_single_mlp(actor_sd, actor.num_experts), strict=False
            )
            self.alg._raw_critic.load_state_dict(donor["critic_state_dict"], strict=True)
        except (RuntimeError, KeyError) as e:
            raise SystemExit(f"[ERROR] --warm_start: {path} does not fit this task's networks.\n        {e}") from e
        bad = [k for k in missing if not k.startswith("mlp.gate.")]
        if unexpected or bad:
            raise SystemExit(f"[ERROR] --warm_start: unexpected keys {unexpected}, missing non-gate keys {bad}")
        self.current_learning_iteration = 0
        uenv = getattr(self.env, "unwrapped", self.env)
        if hasattr(uenv, "common_step_counter"):
            uenv.common_step_counter = 0
        if actor.estimator is not None and not any(k.startswith("estimator.") for k in actor_sd):
            raise SystemExit("[ERROR] --warm_start: this MoE actor has a velocity estimator; use an estimator donor")
        print("[INFO] warm start: experts + std (+ estimator) + critic from donor, gate fresh; optimizer, "
              "iteration counter and curriculum start fresh")

    # ----------------------------------------------------------- checkpoint
    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        stem = os.path.splitext(os.path.basename(path))[0]
        try:
            self.export_policy_to_jit(os.path.dirname(path), f"{stem}_jit.pt")
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] MoE jit export failed for {path}: {e}")
        self._save_terrain(path)

    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True,
             map_location: str | None = None) -> dict:
        infos = super().load(path, load_cfg, strict, map_location)
        if load_cfg is None or load_cfg.get("iteration", True):  # a resume, not a warm start
            self._load_terrain(path)
        return infos


class XTerraMoeHistoryRunner(XTerraMoeRunner):
    """:class:`XTerraMoeRunner` that also loads a checkpoint trained with a
    SHORTER actor history, so ``--resume`` (or ``--warm_start``) can move a run
    from ``widen_from`` to this task's frame count without restarting.

    The checkpoint is widened by :func:`.history_widen.widen_moe_checkpoint`:
    the policy is exactly the donor's at load, and the optimizer moments,
    iteration, curriculum, terrain and route state carry over as in any
    resume. Opt-in: ``widen_from`` (set by the robot runner) is the one donor
    history accepted; any other width mismatch fails as the strict load does.
    The widened file is written to this run's folder as
    ``widened_<stem>_h<N>.pt`` (not matched by the ``model_*.pt`` resume
    pattern) and loaded from there.
    """

    widen_from: int | None = None

    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True,
             map_location: str | None = None) -> dict:
        from xterra_loco.mjlab.rl.arch.moe.history_widen import (
            checkpoint_has_phase,
            checkpoint_history,
            widen_moe_checkpoint,
        )
        from xterra_loco.mjlab.rl.arch.moe.velocity_estimator import ONE_STEP_WIDTH

        actor = self.alg._raw_actor
        new_hist = actor.obs_dim // ONE_STEP_WIDTH
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        old_hist = checkpoint_history(ckpt["actor_state_dict"])
        add_phase = getattr(actor, "phase_estimator", None) is not None and not checkpoint_has_phase(
            ckpt["actor_state_dict"]
        )
        if old_hist == new_hist and not add_phase:
            return super().load(path, load_cfg, strict, map_location)
        if old_hist != new_hist and (self.widen_from is None or old_hist != self.widen_from):
            raise SystemExit(
                f"[ERROR] {os.path.basename(path)} has a {old_hist}-frame actor; this task's actor has "
                f"{new_hist} frames and widens only from {self.widen_from}"
            )
        names = {id(p): n for n, p in actor.named_parameters()}

        def params(opt):
            return [(names.get(id(p)), tuple(p.shape)) for g in opt.param_groups for p in g["params"]]

        est_opt = getattr(self.alg, "estimator_optimizer", None)
        try:
            widened = widen_moe_checkpoint(
                ckpt, new_hist, {k: tuple(v.shape) for k, v in actor.state_dict().items()},
                params(self.alg.optimizer), params(est_opt) if est_opt is not None else None,
                fresh_actor_sd=actor.state_dict(),
            )
        except (KeyError, ValueError) as e:
            raise SystemExit(f"[ERROR] cannot widen {path} to {new_hist} frames: {e}") from e
        out_dir = self.logger.log_dir or tempfile.mkdtemp(prefix="xt_widen_")
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(path))[0]
        out = os.path.join(out_dir, f"widened_{stem}_h{new_hist}.pt")
        torch.save(widened, out)
        phase_txt = " + gait-phase estimator added (fresh init, its head columns at zero)" if add_phase else ""
        print(f"[INFO] actor history {old_hist} -> {new_hist} frames{phase_txt}: widened "
              f"{', '.join(widened['xt_history_widened']['keys'])} (added frames start at zero weight, Adam second moments copied; "
              f"policy unchanged at load) -> {out}")
        return super().load(out, load_cfg, strict, map_location)


class XTerraVelocityEstimatorRunner(TerrainCurriculumMixin, XTerraOnPolicyRunner):
    """XTerra runner for the velocity-estimator actor (``rl/velocity_estimator.py``).

    On top of :class:`XTerraOnPolicyRunner`:

    * startup check that the env's actor layout matches
      ``velocity_estimator.ACTOR_TERMS``;
    * a TorchScript ``model_<N>_jit.pt`` next to every checkpoint (the eval
      scripts rebuild only plain MLPs from state dicts);
    * per-env terrain levels and columns carried through save/load, so a resume
      keeps the terrain curriculum;
    * no re-save of ``model_<N>.pt`` right after resuming at iteration N.
    """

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

    # ------------------------------------------------------------ estimator
    @staticmethod
    def _check_estimator_layout(env: VecEnv, train_cfg: dict) -> None:
        """Fail fast if the env's actor layout differs from the estimator model's.

        ``VelocityEstimatorMLPModel`` derives its internal columns from the fixed
        dhav1w actor layout (``velocity_estimator.ACTOR_TERMS``) so that nothing about
        it has to live in deploy.yaml. An obs edit that changes that layout
        must change ``ACTOR_TERMS`` too; this makes the mismatch an error.
        """
        actor_cfg = train_cfg.get("actor") if isinstance(train_cfg, dict) else None
        if not actor_cfg or "estimator" not in str(actor_cfg.get("class_name", "")):
            return
        from xterra_loco.mjlab.rl.arch.moe.velocity_estimator import ACTOR_TERMS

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
                "actor obs layout does not match velocity_estimator.ACTOR_TERMS:\n"
                f"  env:   {got}\n  model: {list(ACTOR_TERMS)}"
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
        self._save_terrain(path)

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
        # Only a true resume restores the curriculum; a policy-only warm start
        # (``iteration`` off) must start the ramp from the cfg floor.
        if load_cfg is not None and not load_cfg.get("iteration", True):
            return infos
        self._resumed_iter = int(self.current_learning_iteration)
        self._load_terrain(path)
        return infos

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

import torch
from rsl_rl.env import VecEnv

from mjlab.rl import MjlabOnPolicyRunner

from xterra_loco.mjlab.rl.arch.split_arch.deploy_writer import dump_deploy_descriptor

# ``scripts/mjlab/train.py --warm_start <ckpt.pt>`` passes the path through this
# env var. mjlab builds runners as ``runner_cls(env, train_cfg, log_dir,
# device)`` with no route for extra arguments, so an env var is the only
# channel available.
_WARM_START_ENV = "XTERRA_WARM_START"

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
        from xterra_loco.mjlab.rl.arch.split_arch.logging import OrganizedLogger

        self.logger.__class__ = OrganizedLogger

        # rsl-rl's check_nan aborts the whole run on the first non-finite obs
        # (runs have died with NaN in the CRITIC group only). Replace
        # non-finite values (NaN -> 0, inf -> +-100), log how many envs were
        # hit as Metrics/nonfinite_obs_envs and name the term; the env's own
        # bad_root_state termination resets the robot. Bit-identical when
        # every obs is finite.
        from xterra_loco.mjlab.rl.arch.split_arch.obs_guard import guard_step, term_slices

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
        print(f"[INFO] restored speed-curriculum state: {shown}")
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
        # Only a true resume restores the curriculum; a policy-only warm start
        # (``iteration`` off) must start the ramp from the cfg floor.
        if load_cfg is not None and not load_cfg.get("iteration", True):
            return infos
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        xt = loaded.get("xt_curriculum") or {}
        if xt:
            self._restore_curriculum(xt)
        return infos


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


class XTerraSplitVpiesRunner(XTerraVpiesRunner):
    """XTerra runner for the split-head VPIES actor (``rl/split_vpies.py``).

    On top of :class:`XTerraVpiesRunner`: checks that the wheel joints sit at
    the action columns the model routes to its wheel head, and, after a warm
    start with the wheels unlocked, sets the wheel action std to the actor's
    ``unlock_wheel_std`` (the donor's wheel std was frozen at its initial value).
    ``unlock_wheel_std`` None keeps the donor's wheel std (a donor already
    trained with the wheels unlocked).
    """

    def _check_actor_layout(self) -> None:
        super()._check_actor_layout()
        from .velocity_estimator import WHEEL_ACTION_COLS

        uenv = getattr(self.env, "unwrapped", self.env)
        names = list(uenv.scene["robot"].joint_names)
        wheel_names = [names[c] for c in WHEEL_ACTION_COLS]
        if not all("wheel" in n for n in wheel_names) or sum("wheel" in n for n in names) != len(WHEEL_ACTION_COLS):
            raise SystemExit(
                f"[ERROR] split VPIES routes columns {list(WHEEL_ACTION_COLS)} to the wheel head, "
                f"but the robot's joints there are {wheel_names}"
            )

    def warm_start(self, path: str) -> None:
        super().warm_start(path)
        from .split_vpies_ppo import project_std_into_range

        actor = self.alg.get_policy()
        # The donor's std may sit above this run's cap, where the clamp passes
        # no gradient (see split_vpies_ppo.py): bring it inside first.
        project_std_into_range(actor)
        if actor.wheels_locked:
            return
        if actor.unlock_wheel_std is None:
            print("[INFO] warm start: wheels unlocked, donor's wheel action std kept")
        else:
            actor.set_wheel_std(actor.unlock_wheel_std)
            print(f"[INFO] warm start: wheels unlocked, wheel action std set to {actor.unlock_wheel_std}")


class XTerraSplitHeadRunner(XTerraSplitVpiesRunner):
    """XTerra runner for the split-head actor (``rl/split_head.py``).

    The split VPIES runner's layout check, JIT export and warm start (std
    projection, wheel std reset on unlock) work unchanged through the actor's
    ``history_long``, ``term_dims``, ``wheels_locked``, ``unlock_wheel_std``
    and ``set_wheel_std``. On top, startup checks that the env provides what
    the actor and its PPO assume:

    - the estimator's label groups exist, with 5 and 4 columns and no noise;
    - every contact sensor the labels read lists the wheels in the wheel
      joints' order (FL FR RL RR), and the grounded-roll term's wheel joints
      are in that order too;
    - the actor's joint velocity term has the scale the delivered speed undoes
      (``joint_vel_obs_scale``);
    - the actor's command term has no scale and no noise (the split reads raw
      vx).
    """

    def _check_actor_layout(self) -> None:
        super()._check_actor_layout()
        from .split_head import EST_CONTACT_DIM, EST_REGRESSION_DIM
        from .velocity_estimator import ACTOR_TERMS, WHEEL_ACTION_COLS

        actor = self.alg.get_policy()
        uenv = getattr(self.env, "unwrapped", self.env)
        om = uenv.observation_manager
        robot = uenv.scene["robot"]
        wheel_joints = [robot.joint_names[c] for c in WHEEL_ACTION_COLS]
        wheel_legs = [n.split("_wheel")[0] for n in wheel_joints]

        def fail(msg: str) -> None:
            raise SystemExit(f"[ERROR] split head: {msg}")

        # Label groups: present, widths, no noise.
        for group, width in (
            (actor.leg_est_target_group, EST_REGRESSION_DIM),
            (actor.wheel_contact_target_group, EST_CONTACT_DIM),
        ):
            if group not in om.group_obs_dim:
                fail(f"the env has no obs group '{group}' (the leg estimator's label)")
            dim = om.group_obs_dim[group]
            if tuple(dim) != (width,):
                fail(f"obs group '{group}' has shape {tuple(dim)}, the estimator needs ({width},)")
            gcfg = uenv.cfg.observations[group]
            noisy = [n for n, t in gcfg.terms.items() if t.noise is not None]
            if gcfg.enable_corruption and noisy:
                fail(f"label group '{group}' adds noise to {noisy}: labels must be true values")
            for name, tcfg in zip(om.active_terms[group], om._group_obs_term_cfgs[group]):
                sensor = (tcfg.params or {}).get("sensor_name")
                if sensor is not None:
                    prim = [p.split("_wheel")[0] for p in uenv.scene[sensor].primary_names]
                    if prim != wheel_legs:
                        fail(f"'{group}.{name}' reads sensor '{sensor}' with wheels {prim}, "
                             f"not the wheel joint order {wheel_legs}")
                wcfg = (tcfg.params or {}).get("wheel_cfg")
                if wcfg is not None:
                    names = [robot.joint_names[i] for i in wcfg.joint_ids]
                    if names != wheel_joints:
                        fail(f"'{group}.{name}' reads wheel joints {names}, not {wheel_joints}")

        # Actor terms the network reads raw or rescales.
        terms = dict(zip([n for n, _ in ACTOR_TERMS], om._group_obs_term_cfgs["actor"]))
        cmd = terms["command"]
        if cmd.scale not in (None, 1.0) or cmd.noise is not None:
            fail(f"the actor's command term has scale {cmd.scale} / noise {cmd.noise}: the split reads raw vx")
        jv_scale = terms["joint_vel"].scale
        if jv_scale is None or abs(float(jv_scale) - actor.policy.joint_vel_obs_scale) > 1e-9:
            fail(f"the actor's joint_vel scale is {jv_scale}, the model's joint_vel_obs_scale "
                 f"{actor.policy.joint_vel_obs_scale}")
        print(f"[INFO] split head labels OK: '{actor.leg_est_target_group}' ({EST_REGRESSION_DIM}), "
              f"'{actor.wheel_contact_target_group}' ({EST_CONTACT_DIM}), wheels {wheel_legs}")


class XTerraVelocityEstimatorRunner(XTerraOnPolicyRunner):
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
        from xterra_loco.mjlab.rl.arch.split_arch.velocity_estimator import ACTOR_TERMS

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

    # ----------------------------------------------------------- curriculum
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
        terrain = self._terrain_state()
        if not terrain:
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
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
        # Only a true resume restores the curriculum; a policy-only warm start
        # (``iteration`` off) must start the ramp from the cfg floor.
        if load_cfg is not None and not load_cfg.get("iteration", True):
            return infos
        self._resumed_iter = int(self.current_learning_iteration)
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        terrain = loaded.get("xt_terrain") or {}
        if terrain:
            self._restore_terrain(terrain)
        return infos

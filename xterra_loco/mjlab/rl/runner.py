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

from xterra_loco.deploy.mjlab_writer import dump_deploy_descriptor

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
_CURRICULUM_PREFIXES = ("_xt_speed", "_xt_yaw")  # _xt_yaw: opt-in yaw curriculum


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
        from xterra_loco.mjlab.rl.logging import OrganizedLogger

        self.logger.__class__ = OrganizedLogger

        # Replace (and report) non-finite obs instead of letting rsl-rl's
        # check_nan abort the run; see obs_guard.py. Bit-identical when finite.
        from xterra_loco.mjlab.rl.obs_guard import guard_step, term_slices

        _om = getattr(self.env, "unwrapped", self.env).observation_manager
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
                print(f"[WARN] deploy.yaml not written: {e}")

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
        # Opt-in ``cap_override`` (speed curriculum): the env's first reset runs
        # BEFORE this restore and already marked the override as applied. If the
        # checkpoint comes from a task that never applied it, clear the mark so
        # the restored cap is overridden on the next curriculum call. Old tasks
        # never set this flag, so this is a no-op for them.
        if "_xt_speed_override_done" not in xt and hasattr(uenv, "_xt_speed_override_done"):
            delattr(uenv, "_xt_speed_override_done")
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
    def _terrain_state(self) -> dict | None:
        """Per-env terrain level + column (generated curriculum terrain only)."""
        uenv = getattr(self.env, "unwrapped", self.env)
        terrain = getattr(getattr(uenv, "scene", None), "terrain", None)
        origins = getattr(terrain, "terrain_origins", None)
        if origins is None:
            return None
        return {
            "levels": terrain.terrain_levels.detach().cpu(),
            "types": terrain.terrain_types.detach().cpu(),
            "grid": tuple(origins.shape[:2]),
        }

    def _restore_terrain(self, st: dict) -> None:
        """Put each env back on its saved level/column. Skipped (levels restart
        at the cfg's initial level) if the fleet size or the terrain grid
        changed, since the saved indices would then point elsewhere."""
        uenv = getattr(self.env, "unwrapped", self.env)
        terrain = getattr(getattr(uenv, "scene", None), "terrain", None)
        origins = getattr(terrain, "terrain_origins", None)
        if origins is None:
            return
        if tuple(origins.shape[:2]) != tuple(st["grid"]) or st["levels"].shape[0] != uenv.num_envs:
            print(f"[WARN] terrain levels not restored: saved grid {tuple(st['grid'])} / "
                  f"{st['levels'].shape[0]} envs vs now {tuple(origins.shape[:2])} / {uenv.num_envs}")
            return
        dev = terrain.terrain_levels.device
        terrain.terrain_levels[:] = st["levels"].to(dev)
        terrain.terrain_types[:] = st["types"].to(dev)
        terrain.env_origins[:] = origins[terrain.terrain_levels, terrain.terrain_types]
        print(f"[INFO] restored terrain levels: mean {terrain.terrain_levels.float().mean():.2f}")

    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        xt = self._curriculum_state()
        terr = self._terrain_state()
        if not xt and terr is None:
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if xt:
            ckpt["xt_curriculum"] = xt
        if terr is not None:
            ckpt["xt_terrain"] = terr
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
        if loaded.get("xt_terrain"):
            self._restore_terrain(loaded["xt_terrain"])
        return infos


class XTerraVpiesRunner(XTerraOnPolicyRunner):
    """XTerra runner for the VPIES actor (``xterra_loco/vpies``).

    Adds a startup check that the model's term layout matches the env's actor
    group, and writes a TorchScript deployment policy (Eq. 14: scaffold
    removed, z = 0) next to every checkpoint as ``model_<N>_jit.pt``. The
    evaluator rebuilds only plain MLPs from state dicts, so the jit file is
    what ``scripts/eval_hs_dhav1w.sh`` and sim2sim load for this actor.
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

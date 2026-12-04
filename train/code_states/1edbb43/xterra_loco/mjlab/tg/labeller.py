"""``TeacherLabeller``: the TG teacher as a distillation labeller in the student env (spec 8).

rsl_rl's ``Distillation`` builds the teacher with ``env.num_actions`` outputs (16 in the student
env), while the TG teacher's policy emits the 20-d residual. The labeller is the PPO teacher's
``TeacherMLPModel`` (385 -> 20, mirror-averaged, same state-dict keys, so
``alg.load(ckpt, {"teacher": True}, strict=True)`` takes a teacher ``actor_state_dict``) followed by
the stateless ``GaitTGDecoder``, and returns the decoded 16-d action in the stock deploy order and
units: the action the student's eight stock ``Pos_*`` / ``Vel_*`` terms must output to produce the
targets ``GaitTGAction`` would apply in the teacher env.

It is bound to the env after construction (``bind_env``, called by the distillation runner) and
then feeds the decoder exactly as ``GaitTGAction.process_actions`` does: the ``gait_clock`` command
term, the twist command, the robot's TRUE ``projected_gravity_b`` and TRUE forward base velocity
``root_link_lin_vel_b[:, 0]``, with the decoder built from the robot's default pose (checked against
``INIT_STATE``), its soft joint limits and the env's ``step_dt``. Labels are deterministic (the
residual is the distribution's mean) and the labeller holds no per-env state: the clock lives in the
env's command manager, the decoder only has constant buffers. The env and the decoder are kept out
of the ``nn.Module`` tree, so ``state_dict`` / ``.to`` see the MLP only and the float64 decoder is
never cast.
"""
from __future__ import annotations

from pathlib import Path

import torch
from rsl_rl.modules import HiddenState
from tensordict import TensorDict

from xterra_loco.mjlab.rl.teacher import TEACHER_ACTION_DIM, TeacherMLPModel
from xterra_loco.mjlab.tg.decoder import DEPLOY_JOINT_NAMES, LEG_COLS, GaitTGDecoder, default_q16
from xterra_loco.mjlab.tg.profiles import DEFAULT_TABLE_PATH

LABEL_DIM = 16


class TeacherLabeller(TeacherMLPModel):
    """TG teacher MLP (385 -> 20 residual) -> ``GaitTGDecoder`` -> decoded raw-16 [B, 16]."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        *args,
        clock_name: str = "gait_clock",
        twist_name: str = "twist",
        entity_name: str = "robot",
        table_path: str | Path = DEFAULT_TABLE_PATH,
        **kwargs,
    ) -> None:
        if output_dim != LABEL_DIM:
            raise ValueError(f"TeacherLabeller labels the {LABEL_DIM}-d stock action, got output_dim {output_dim}")
        super().__init__(obs, obs_groups, obs_set, TEACHER_ACTION_DIM, *args, **kwargs)
        self.clock_name = clock_name
        self.twist_name = twist_name
        self.entity_name = entity_name
        self.table_path = table_path
        # Outside the module tree (plain __dict__ entries, not submodules / buffers).
        object.__setattr__(self, "_env", None)
        object.__setattr__(self, "_decoder", None)

    # -- binding -----------------------------------------------------------------------------------

    def bind_env(self, env) -> None:
        """Attach the (unwrapped) env whose clock / twist / robot the decoder reads."""
        uenv = getattr(env, "unwrapped", env)
        cm = uenv.command_manager
        clock = cm.get_term(self.clock_name)  # raises on a missing term
        if not hasattr(clock, "phase") or not hasattr(clock, "on"):
            raise TypeError(f"command {self.clock_name!r} is not a gait clock")
        cm.get_command(self.twist_name)
        ent = uenv.scene[self.entity_name]
        ids, names = ent.find_joints(list(DEPLOY_JOINT_NAMES), preserve_order=True)
        if tuple(names) != DEPLOY_JOINT_NAMES:
            raise ValueError(f"robot joints {names} are not the deploy order {DEPLOY_JOINT_NAMES}")
        dev = uenv.device
        ids_t = torch.tensor(ids, dtype=torch.long, device=dev)
        q16 = default_q16(device=dev)
        n = uenv.num_envs
        # Same contract as GaitTGAction: raw-16 is defined against the stock offset (INIT_STATE).
        if not torch.allclose(ent.data.default_joint_pos[:, ids_t], q16.expand(n, 16), atol=1e-6):
            raise ValueError("robot default_joint_pos differs from INIT_STATE; raw-16 labels would not match Pos_*")
        soft = ent.data.soft_joint_pos_limits[0, ids_t[list(LEG_COLS)]]
        decoder = GaitTGDecoder(n, dev, q16, self.table_path, step_dt=uenv.step_dt, soft_limits=soft)
        object.__setattr__(self, "_env", uenv)
        object.__setattr__(self, "_decoder", decoder)

    @property
    def bound(self) -> bool:
        return self._env is not None

    def _require_env(self):
        if self._env is None:
            raise RuntimeError("TeacherLabeller is not bound to an env: call bind_env(env) first")
        return self._env

    def command_vx(self) -> torch.Tensor:
        """[B] commanded forward velocity (the twist command), used to route the labels."""
        return self._require_env().command_manager.get_command(self.twist_name)[:, 0]

    # -- labels ------------------------------------------------------------------------------------

    def residual(self, obs: TensorDict) -> torch.Tensor:
        """[B, 20] the teacher's deterministic (mirror-averaged mean) TG residual."""
        return TeacherMLPModel.forward(self, obs, stochastic_output=False)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        """[B, 16] decoded raw-16 label (deterministic whatever ``stochastic_output`` says)."""
        env = self._require_env()
        res = TeacherMLPModel.forward(self, obs, masks, hidden_state, stochastic_output=False)
        if res.shape[0] != env.num_envs:
            raise ValueError(f"labeller batch {res.shape[0]} != num_envs {env.num_envs}: the decoder reads the "
                             "env's per-env clock state, so labels exist only for the live rollout batch")
        cm = env.command_manager
        data = env.scene[self.entity_name].data
        out = self._decoder(cm.get_term(self.clock_name), cm.get_command(self.twist_name),
                            data.projected_gravity_b, res, data.root_link_lin_vel_b[:, 0])
        return out.raw16.to(res.dtype)


def check_student_layout(env, train_cfg: dict | None = None) -> None:
    """Raise ``RuntimeError`` unless the built env matches the student contract (spec 8):

    - ``actor`` is ``estimator.ACTOR_TERMS`` x 6 frames (360), the deploy layout;
    - ``teacher`` is ``teacher.TEACHER_TERMS`` (385), the TG labeller's input;
    - the action manager takes the stock 16-d action;
    - ``gait_clock`` is a fixed-mode gait clock whose ``v_on`` equals the routing threshold
      ``train_cfg["algorithm"]["route_v"]`` (the TG labels exist exactly where the clock runs);
    - ``train_cfg["obs_groups"]`` feeds student <- ``actor``, teacher <- ``teacher``.
    """
    from xterra_loco.mjlab.rl.estimator import ACTOR_TERMS
    from xterra_loco.mjlab.rl.teacher import ACTOR_HISTORY, ACTOR_OBS_DIM, TEACHER_TERMS, _group_layout

    uenv = getattr(env, "unwrapped", env)
    errors = []
    groups = uenv.cfg.observations
    for group in ("actor", "teacher"):
        if group not in groups:
            errors.append(f"observation group {group!r} missing")
    if not errors:
        actor = _group_layout(uenv, "actor")
        width = sum(d * h for _, d, h in actor)
        if ([(n, d) for n, d, _ in actor] != list(ACTOR_TERMS) or {h for *_, h in actor} != {ACTOR_HISTORY}
                or width != ACTOR_OBS_DIM):
            errors.append(f"actor group is {width}-d {actor}, expected estimator.ACTOR_TERMS x {ACTOR_HISTORY}")
        teacher = _group_layout(uenv, "teacher")
        if tuple(teacher) != TEACHER_TERMS:
            errors.append(f"teacher group {teacher} != teacher.TEACHER_TERMS {list(TEACHER_TERMS)}")
    total = int(uenv.action_manager.total_action_dim)
    if total != LABEL_DIM:
        errors.append(f"action manager takes {total}-d actions, expected the stock {LABEL_DIM}")
    clock_cfg = (uenv.cfg.commands or {}).get("gait_clock")
    if clock_cfg is None or getattr(clock_cfg, "mode", None) != "fixed":
        errors.append(f"gait_clock command missing or not in fixed mode: {clock_cfg!r}")
    tc = train_cfg if isinstance(train_cfg, dict) else {}
    route_v = (tc.get("algorithm") or {}).get("route_v")
    if clock_cfg is not None and route_v is not None and float(route_v) != float(clock_cfg.v_on):
        errors.append(f"routing threshold {route_v} != gait clock v_on {clock_cfg.v_on}")
    obs_groups = tc.get("obs_groups")
    if obs_groups is not None:
        got = {k: tuple(v) for k, v in obs_groups.items()}
        if got.get("student") != ("actor",) or got.get("teacher") != ("teacher",):
            errors.append(f"runner obs_groups {got} must map student -> actor, teacher -> teacher")
    if errors:
        raise RuntimeError("TG student layout check failed:\n  " + "\n  ".join(errors))

"""E2: E1 + the CPG contact schedule as critic-only input.

Builds on :func:`.e1_hs6_env_cfg.dhav1w_hs6_env_cfg`. Adds the ``cpg``
command (``mdp.cpg_command.CpgContactCommand``: a Table I gait drawn per env
on reset, clock advanced once per 0.02 s policy step) and appends its four
smooth contact states LAST to the critic group (414 -> 418). The actor group,
actions and deploy.yaml are unchanged; no reward reads the CPG yet.

Warm start from a 414-critic donor goes through ``Dhav1wCpgRunner``, which
widens the critic's first layer with zeroed CPG columns.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp.cpg_command import CpgContactCommandCfg

from .e1_hs6_env_cfg import X_MAX_HS6, dhav1w_hs6_env_cfg

CPG_COMMAND = "cpg"
CPG_CRITIC_TERM = "cpg_contact"


def add_cpg_critic(cfg: ManagerBasedRlEnvCfg, gait_mode: str = "paper_random") -> None:
    """Add the ``cpg`` command and its critic term (appended last)."""
    cfg.commands[CPG_COMMAND] = CpgContactCommandCfg(gait_mode=gait_mode, v_top=X_MAX_HS6)
    cfg.observations["critic"].terms[CPG_CRITIC_TERM] = ObservationTermCfg(
        func=envs_mdp.generated_commands,
        params={"command_name": CPG_COMMAND},
        clip=(-100.0, 100.0),
    )


def dhav1w_cpg_critic_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_hs6_env_cfg(play=play)
    add_cpg_critic(cfg)
    return cfg

"""csw_sprint's RL config (Settle: MoE route + mirror + std stages) with A10 kickstarting (DISTIL_PROGRESS.md §4).

On top of :func:`.moe_fly_trot_scratch_settle_rl_cfg.dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg`; only the
algorithm class changes, to :class:`xterra_loco.mjlab.rl.kickstart_ppo.KickstartPPO` with every parent field kept.
Same networks and the same experiment name as the csw_sprint run, so ``--resume --load_run
2026-11-27_03-21-33_csw_sprint --checkpoint model_10800.pt`` continues it (optimizer, std stage, route state,
speed caps) and adds the two behaviour-cloning terms.

``BC_ACTION_WEIGHTS``: 1 / variance of A10's actions over the 12 recorded rollouts (§3.3), averaged per joint
type so the weights are left/right symmetric (the mirror loss stays consistent): hip var 3.39, thigh 1.66,
calf 4.98, wheel 5.64 (raw action units).

``a_coef`` / ``b_coef`` schedules: DISTIL_PROGRESS.md §4.2 (no critic warm-up: a resume keeps 10800's critic).

Set after the server smoke run (DISTIL_PROGRESS.md §5.3):

* ``A_WARMUP_ITERS`` 100: lambda_A ramps 0 -> 0.5 over the first 100 updates. At full weight from the first update
  the A10 term (loss 8.4 at 10800) pushed the per-update KL to 0.41-0.58 (csw_sprint: 0.014) and the adaptive LR to
  its 1e-5 floor, which the control run would not share.
* ``A_MAX_PAYLOAD_KG`` 15.5: every training payload (10-15 kg draws, 25 % none). With 10 kg, 75 % of the robots were
  excluded and only 2.5 % of the samples were in A10's region. A10 was trained with 0-15 kg and the server sweep
  passed its 15 kg cases except the corner COM shift (which failed at 10 kg too).
"""

import dataclasses

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import KickstartPpoCfg, MoeStdSchedulePpoCfg

from .moe_fly_trot_scratch_settle_rl_cfg import dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg

TEACHER_PATH = "runs/a10_200/a10_200/model_200_jit.pt"  # relative to the repo root (train.py's cwd)
_W = {"hip": 1 / 3.39, "thigh": 1 / 1.66, "calf": 1 / 4.98, "wheel": 1 / 5.64}
A_WARMUP_ITERS = 100
A_MAX_PAYLOAD_KG = 15.5  # above the 15 kg top draw, so no float edge excludes it
BC_ACTION_WEIGHTS = tuple(round(_W[j], 4) for _ in range(4) for j in ("hip", "thigh", "calf", "wheel"))


def dhav1w_moe_distil_a10_ppo_runner_cfg(
    teacher_path: str | None = TEACHER_PATH, **moe_kwargs
) -> RslRlOnPolicyRunnerCfg:
    """``teacher_path=None``: retention-only kickstarting (the A10 term off)."""
    cfg = dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    alg = cfg.algorithm
    assert type(alg) is MoeStdSchedulePpoCfg, type(alg)
    fields = {f.name: getattr(alg, f.name) for f in dataclasses.fields(alg) if f.name != "class_name"}
    cfg.algorithm = KickstartPpoCfg(
        **fields, teacher_path=teacher_path, bc_action_weights=BC_ACTION_WEIGHTS,
        a_warmup_iters=A_WARMUP_ITERS, a_max_payload_kg=A_MAX_PAYLOAD_KG,
    )
    return cfg

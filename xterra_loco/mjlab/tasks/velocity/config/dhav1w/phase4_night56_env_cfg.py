"""Blind all-terrain training with matched contact templates on straight flat runs."""

import torch
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gait
from xterra_loco.mjlab.tasks.velocity.mdp.contact_terminations import latched_any_contact

from .phase4_deploy_env_cfg import LATCHED
from .phase4_gait_env_cfg import _meas_env_cfg
from .phase4_motor_env_cfg import _runner


HALF_BOUND = (7, 9, 0, 0)
FLYING_TROT = (0, 8, 8, 0)
TEMPLATE_TICKS = 16
TEMPLATE_STEP_DT = 0.020


def template_weights(onsets, device, *, stance_ticks=6, mirror=True):
    """Weights for every phase of a contact template, optionally including its mirror."""
    if len(onsets) != 4 or any(not isinstance(t, int) or not 0 <= t < TEMPLATE_TICKS for t in onsets):
        raise ValueError("Expected four onset ticks in [0, 15], ordered FL, FR, RL, RR")
    if not 0 < stance_ticks < TEMPLATE_TICKS:
        raise ValueError("Template stance must be shorter than a cycle and at least one tick")
    fl, fr, rl, rr = onsets
    leads = (onsets, (fr, fl, rr, rl)) if mirror else (onsets,)
    tick = torch.arange(TEMPLATE_TICKS, device=device)[:, None]
    weights = []
    for lead in leads:
        support = (tick - torch.tensor(lead, device=device)) % TEMPLATE_TICKS < stance_ticks
        # Mean contact in prescribed stance minus mean contact in prescribed swing.
        template = support.float() / support.sum() - (~support).float() / (~support).sum()
        weights.extend(template.roll(phase, dims=0).flatten() for phase in range(TEMPLATE_TICKS))
    return torch.stack(weights, dim=1)


def score_template(occupancy, weights):
    """Best phase score in [0, 1] for each [cycle ticks, 4 wheels] occupancy window."""
    return (occupancy.flatten(1) @ weights).amax(dim=1).clamp(0, 1)


class GaitTemplateReward(ManagerTermBase):
    """Score a rolling stride against all phases and its left/right reflection."""

    def __init__(self, cfg, env):
        super().__init__(env)
        if abs(env.step_dt - TEMPLATE_STEP_DT) > 1e-6:
            raise ValueError("Gait template timing requires a 20 ms policy step")
        self.weights = template_weights(cfg.params["onsets"], env.device)
        self.history = torch.zeros(env.num_envs, TEMPLATE_TICKS, 4, device=env.device)
        self.age = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.cursor = 0
        self.totals = torch.zeros(5, device=env.device, dtype=torch.float64)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.history[ids] = 0
        self.age[ids] = 0

    def record(self, occupancy):
        # All cyclic shifts are tested, so ring storage already has the right order.
        self.history[:, self.cursor] = occupancy
        self.cursor = (self.cursor + 1) % TEMPLATE_TICKS
        self.age.add_(1).clamp_max_(TEMPLATE_TICKS)
        return score_template(self.history, self.weights) * (self.age == TEMPLATE_TICKS)

    def __call__(self, env, onsets):
        forces = env.scene[gait.GAIT_SPEC.sensor_name].data.force_history
        support = -forces[..., 2] > gait.GAIT_SPEC.contact_n
        occupancy = support.float().mean(dim=2)
        mask = gait.sprint_mask(env, cmd_min=3.5)
        score = self.record(occupancy)
        self.age.masked_fill_(~mask, 0)
        gate = gait.track_gate(env, tol_full=0.3, tol_zero=1.2, mask=mask)
        paid = score * gate
        ready = mask & (self.age == TEMPLATE_TICKS)
        airborne = (~support.any(dim=1)).float().mean(dim=1)
        self.totals += torch.stack((ready.sum(), (score * ready).sum(), paid.sum(),
                                    (airborne * ready).sum(), (gate * ready).sum()))
        return paid


def gait_template_stats(env, env_ids):
    term = env.reward_manager.get_term_cfg("gait_template").func
    return dict(zip(("eligible_steps", "score_sum", "paid_sum", "air_sum", "gate_sum"),
                    term.totals.unbind(), strict=True))


def night56_env_cfg(play=False, onsets=HALF_BOUND, *, speed_floor=2.0, terminate_self_contacts=True,
                    full_targets=False, nonflat_dash_frac=0.25):
    cfg = _meas_env_cfg(play, "stab2")
    cfg.events["leg_motor_law"].params["exact_frac"] = 1.0
    gen = cfg.scene.terrain.terrain_generator
    gen.sub_terrains["random_rough"].scale_with_difficulty = True
    if play or terminate_self_contacts:
        for name in LATCHED:
            cfg.terminations[name] = TerminationTermCfg(func=latched_any_contact, params={"sensor_name": name})
    # Without these terminations, Stab2's limb_contact reward still consumes the substep latches.
    tw = cfg.commands["twist"]
    if play:
        tw.ranges.lin_vel_x = (-1.0, 7.5)
        return cfg

    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.events["reset_base"].params["hard_frac"] = 0.0
    # Start each reset nominal, then draw an exact corner/centre or a continuous PS load.
    cfg.events["base_inertia"].params["zero_frac"] = 1.0
    cfg.events["payload_full_cases"].params["frac"] = 0.20
    cfg.events["payload_ps_uniform"].params.update(frac=0.125, mass_range=(10.0, 10.0))

    tw.dash_terrains = tuple(gen.sub_terrains)
    tw.dash_frac_by_terrain = {
        name: 0.50 if name == "flat" else nonflat_dash_frac for name in tw.dash_terrains
    }
    tw.dash_cap_band = 0.10
    tw.dash_full_target = False
    # Set the first command draw and the exam floor from the same value.
    tw.ranges.lin_vel_x = (-1.0, speed_floor)
    caps = {"obstacles": (1.5, 6.5), "random_rough": (2.0, 7.0),
            "hf_pyramid_slope": (2.0, 6.5), "hf_pyramid_slope_inv": (2.0, 6.5)}
    if full_targets:
        # Arm 5: the reward target is the observed command on every tile (dashes included); difficulty comes
        # from the terrain rows only. Capped targets under a full observed command taught undershooting.
        tw.dash_full_target = True
        caps = {name: (7.5, 7.5) for name in caps}
    tw.terrain_target_caps = {name: lo for name, (lo, _) in caps.items()}
    cfg.curriculum["terrain_target_caps"].params.update(
        caps=caps, exam_min_row={"obstacles": 13, "random_rough": 15,
                                 "hf_pyramid_slope": 10, "hf_pyramid_slope_inv": 10},
        max_ref_hazard=0.05, min_exposure_episodes=50.0, min_capped_episodes=10.0,
    )
    cfg.curriculum["terrain_levels"].params.update(
        promote_ratio=0.80, demote_ratio=0.40, retain_top_row=True, exclude_boundary_promotions=True,
    )
    cfg.curriculum["speed_levels"].params.update(
        x_min=speed_floor, x_max=7.5, step=0.25, promote_err=0.10, max_abs_err_up=0.35,
    )
    cfg.rewards["gait_template"] = RewardTermCfg(
        func=GaitTemplateReward, weight=2.0, params={"onsets": onsets},
    )
    cfg.curriculum["gait_template"] = CurriculumTermCfg(func=gait_template_stats)
    return cfg


def night56_runner_cfg(suffix="Night56", *, fixed_ppo_lr: float | None = None):
    cfg = _runner(f"phase4_{suffix.lower()}")
    cfg.num_steps_per_env = 48
    cfg.max_iterations = 2500
    cfg.save_interval = 250
    cfg.algorithm.actor_freeze_updates = 25
    if fixed_ppo_lr is None:
        cfg.algorithm.learning_rate = 1e-4
        cfg.algorithm.max_learning_rate = 3e-4
    else:
        cfg.algorithm.schedule = "fixed"
        cfg.algorithm.learning_rate = fixed_ppo_lr
    return cfg

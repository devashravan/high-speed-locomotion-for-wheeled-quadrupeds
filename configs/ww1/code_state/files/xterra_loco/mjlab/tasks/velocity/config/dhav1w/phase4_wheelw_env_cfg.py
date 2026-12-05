"""WheelW stage (4 Dec wheel change): the m22 copy stage (ObjD2 chain) on the organiser's slower wheel.

The real wheel is meant to top out at 35 rad/s (the organiser's 33-35, instead of 40), but on hardware it may come out
lower (battery, wear) or higher. Each env gets its own top wheel speed W (event ``wheel_max_speed``: wheel joint
damping set so a free wheel settles at W):
  - at reset: half the draws from the nominal band XT_WW_CORE (34-36), the other half from XT_WW_RANGE (30-40);
  - during the episode: on XT_WW_REDRAW_FRAC of the envs whose interval fires (every XT_WW_REDRAW_S seconds), W is
    drawn again, so the policy also meets a wheel that changes under it in the middle of a run;
  - every draw is ramped from the parent's 40 rad/s over XT_WW_RAMP updates.
The policy cannot read W and cannot key its gait to one wheel speed: it has to tell from its own wheel-speed history
when the wheels stop gaining and push with the legs instead of asking the wheels for more.

The teacher side gets W through an extra observation group ``xt_wscale`` (40 / W, privileged, not in the actor or
critic groups); ``xterra_loco.mjlab.rl.wheel_bc.WheelTrackBCPPO`` uses it to show the teacher the wheel speeds as
they would read on the 40 rad/s wheel. Actor observations, actions, gains, clips and deploy.yaml are unchanged.

Env vars:
  XT_WW_RANGE        wide W range, rad/s (default "30,40")
  XT_WW_CORE         nominal W band (default "34,36")
  XT_WW_CORE_FRAC    share of draws from the nominal band (default 0.5)
  XT_WW_START        W at the start of the ramp (default 40, the parent's wheel)
  XT_WW_RAMP         ramp length in updates (default 150; 0 = full range from the first reset)
  XT_WW_SPU          env steps per update, to turn updates into env steps (default 48, as m22's num_steps_per_env)
  XT_WW_REDRAW_S     mid-episode redraw interval, seconds (default "2,6")
  XT_WW_REDRAW_FRAC  share of firing envs that get a new W (default 0.3; 0 = W fixed for the episode)
  XT_WW_PLAY         play config: fixed W for every env (default 35)
"""

from __future__ import annotations

import os

from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import wheel_max_speed
from xterra_loco.mjlab.tasks.velocity.mdp.observations import wheel_obs_scale

from .phase4_arm21s_env_cfg import arm21d2_env_cfg


def _pair(name: str, default: str) -> tuple[float, float]:
    v = tuple(float(x) for x in os.environ.get(name, default).split(","))
    assert len(v) == 2 and v[0] <= v[1], (name, v)
    return v


WW_RANGE = _pair("XT_WW_RANGE", "30,40")
WW_CORE = _pair("XT_WW_CORE", "34,36")
WW_CORE_FRAC = float(os.environ.get("XT_WW_CORE_FRAC", "0.5"))
WW_START = float(os.environ.get("XT_WW_START", "40"))
WW_RAMP = int(os.environ.get("XT_WW_RAMP", "150"))
WW_SPU = int(os.environ.get("XT_WW_SPU", "48"))
WW_REDRAW_S = _pair("XT_WW_REDRAW_S", "2,6")
WW_REDRAW_FRAC = float(os.environ.get("XT_WW_REDRAW_FRAC", "0.3"))
WW_PLAY = float(os.environ.get("XT_WW_PLAY", "35"))
WW_REF = 40.0          # the wheel the parent was trained on
assert 25.0 <= WW_RANGE[0] and max(WW_RANGE[1], WW_CORE[1], WW_START) <= 44.0, (WW_RANGE, WW_CORE, WW_START)


def wheelw_env_cfg(play: bool = False):
    cfg = arm21d2_env_cfg(play)
    if play:
        cfg.events["wheel_max_speed"] = EventTermCfg(
            func=wheel_max_speed, mode="reset",
            params={"w_range": (WW_PLAY, WW_PLAY), "w_start": WW_PLAY, "ramp_steps": 0})
        return cfg
    draw = {"w_range": WW_RANGE, "w_start": WW_START, "ramp_steps": WW_RAMP * WW_SPU,
            "core_range": WW_CORE, "core_frac": WW_CORE_FRAC}
    cfg.events["wheel_max_speed"] = EventTermCfg(func=wheel_max_speed, mode="reset", params=dict(draw))
    if WW_REDRAW_FRAC > 0.0:
        cfg.events["wheel_max_speed_redraw"] = EventTermCfg(
            func=wheel_max_speed, mode="interval", interval_range_s=WW_REDRAW_S,
            params={**draw, "frac": WW_REDRAW_FRAC})
    cfg.observations["xt_wscale"] = ObservationGroupCfg(
        terms={"wscale": ObservationTermCfg(func=wheel_obs_scale, params={"w_ref": WW_REF})},
        enable_corruption=False,
    )
    return cfg

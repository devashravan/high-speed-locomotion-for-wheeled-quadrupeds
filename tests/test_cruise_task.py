"""Phase4-Cruise (Claude + Codex rounds 47-48, 24 Nov): the policy overshoots forward commands between 4 and 5.5 m/s
(4.5 -> 5.43 unloaded, 4.86 with 10 kg) although its speed estimate is right. Cruise lane: part of the flat dash
resets hold ONE intermediate speed for the whole episode. Cruise term: the steady speed error on such commands."""
import math
import types as T

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_gait_env_cfg as G


def test_cruise_override_draws_the_intermediate_speeds():
    from xterra_loco.mjlab.tasks.velocity.mdp import commands as xc
    speed = torch.tensor([6.0, 6.2, 5.6, 6.4])
    pick = torch.tensor([True, False, True, False])
    u = torch.tensor([0.0, 0.5, 1.0, 0.25])
    out = xc.cruise_override(speed, pick, u, (3.5, 5.5))
    assert torch.allclose(out, torch.tensor([3.5, 6.2, 5.5, 6.4]))            # picked: lo + u (hi - lo); others kept
    assert torch.equal(xc.cruise_override(speed, torch.zeros(4, dtype=torch.bool), u, (3.5, 5.5)), speed)


def _env(n, cmd, v, step=0, cruise=None):
    data = T.SimpleNamespace(root_link_lin_vel_w=v, heading_w=torch.zeros(n))
    term = T.SimpleNamespace(is_cruise_env=torch.ones(n, dtype=torch.bool) if cruise is None else cruise)
    return T.SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02, common_step_counter=step,
                             scene={"robot": T.SimpleNamespace(data=data)},
                             command_manager=T.SimpleNamespace(get_command=lambda name: cmd,
                                                               get_term=lambda name: term))


def _steps(term, env, k, **kw):
    out = None
    for _ in range(k):
        env.common_step_counter += 1
        out = term(env, **kw)
    return out


def test_cruise_speed_error_charges_the_steady_error_only():
    from xterra_loco.mjlab.tasks.velocity.mdp import track_rewards as tk
    n = 6
    #                 over    under   sprint  slow    turning  half weight
    cmd = torch.tensor([[4.5, 0, 0], [4.5, 0, 0], [6.0, 0, 0], [2.5, 0, 0], [4.5, 0, 0.3], [5.75, 0, 0]])
    v = torch.zeros(n, 3)
    v[:, 0] = torch.tensor([5.4, 4.0, 6.5, 3.5, 5.4, 6.35])
    env = _env(n, cmd, v)
    term = tk.cruise_speed_error(T.SimpleNamespace(params={}), env)
    term.reset(torch.arange(n))
    kw = dict(command_name="twist_target", window_s=1.0, settle_s=2.5, settle_ramp_s=1.0, full=(3.5, 5.5),
              zero=(3.0, 6.0))
    out = _steps(term, env, 100, **kw)                               # 2.0 s: still settling, nothing is charged
    assert torch.all(out == 0)
    out = _steps(term, env, 51, **kw)                                # 3.0 s: the charge fades in (Codex r48)
    assert abs(float(out[0]) - 0.9 * 0.5) < 0.02
    out = _steps(term, env, 30, **kw)                                # 3.6 s on the command: in full
    # the same charge for 0.9 m/s too fast and 0.5 m/s too slow per m/s; nothing at the 6 m/s sprint, below
    # 3 m/s or while turning; half weight at 5.75
    assert torch.allclose(out, torch.tensor([0.9, 0.5, 0.0, 0.0, 0.0, 0.3]), atol=1e-3)
    assert torch.equal(term(env, **kw), out)                         # a second call in the same step: no update
    v[0, 0] = 4.5                                                    # it comes back to the command: the error decays
    out = _steps(term, env, 50, **kw)                                # one window later: e^-1 of it is left
    assert abs(float(out[0]) - 0.9 * math.exp(-1.0)) < 0.03
    cmd[1, 0] = 5.0                                                  # a new command restarts the settling time
    out = _steps(term, env, 10, **kw)
    assert float(out[1]) == 0 and float(out[0]) > 0
    term.reset(torch.tensor([0]))
    assert float(_steps(term, env, 1, **kw)[0]) == 0


def test_cruise_speed_error_is_for_cruise_robots_and_restarts_when_eligible_again():
    """Codex round 49: only the cruise lane is charged; the clock restarts at an episode reset even when the
    same speed is drawn again and when a robot comes back to a straight command; it runs on through the
    sampler's 4.5 s ticks of a held dash (the term never looks at the sampler's clock)."""
    from xterra_loco.mjlab.tasks.velocity.mdp import track_rewards as tk
    n = 3
    cmd = torch.tensor([[4.5, 0.0, 0.0]] * n)
    v = torch.zeros(n, 3)
    v[:, 0] = 5.4
    cruise = torch.tensor([True, False, True])
    env = _env(n, cmd, v, cruise=cruise)
    term = tk.cruise_speed_error(T.SimpleNamespace(params={}), env)
    term.reset(torch.arange(n))
    kw = dict(command_name="twist_target")
    out = _steps(term, env, 300, **kw)                               # 6 s: past a 4.5 s resample tick
    assert abs(float(out[0]) - 0.9) < 1e-3 and float(out[1]) == 0    # the ordinary robot is never charged
    term.reset(torch.tensor([0]))                                    # episode reset, the same 4.5 is drawn again
    out = _steps(term, env, 100, **kw)
    assert float(out[0]) == 0 and abs(float(out[2]) - 0.9) < 1e-3
    cmd[2, 2] = 0.4                                                  # robot 2 is told to turn for a moment
    _steps(term, env, 5, **kw)
    cmd[2, 2] = 0.0
    out = _steps(term, env, 100, **kw)                               # straight again: its 2.5 s start over
    assert float(out[2]) == 0
    out = _steps(term, env, 100, **kw)
    assert abs(float(out[2]) - 0.9) < 1e-3


def test_cruise_wiring():
    from xterra_loco.mjlab.tasks.velocity.mdp import track_rewards as tk
    names = [s for s, _e, _r in G.phase4_cruise_tasks()]
    assert names == ["CruiseFast", "CruisePenFast", "CruiseStab2", "CruisePenStab2"]
    for base in ("fast", "stab2"):
        ctl = G._meas_env_cfg(False, base)
        for pen in (False, True):
            cfg = G._cruise_env_cfg(False, base, pen)
            tw, tw0 = cfg.commands["twist"], ctl.commands["twist"]
            assert tw.dash_cruise_frac == 0.30 and tw.dash_cruise_range == (3.5, 5.5) and tw0.dash_cruise_frac == 0.0
            assert tw.dash_range == tw0.dash_range and tw.rel_dash_envs == tw0.rel_dash_envs
            new = [k for k in cfg.rewards if k not in ctl.rewards]
            assert new == (["cruise_speed_error"] if pen else [])
            assert {k: v.weight for k, v in ctl.rewards.items()} == {k: cfg.rewards[k].weight for k in ctl.rewards}
            assert list(cfg.events) == list(ctl.events) and list(cfg.curriculum) == list(ctl.curriculum)
            assert cfg.events["leg_motor_law"].params["measured_frac"] == 1.0
            if pen:
                t = cfg.rewards["cruise_speed_error"]
                assert t.func is tk.cruise_speed_error and t.weight == -1.25
                assert t.params["full"] == (3.5, 5.5) and t.params["zero"] == (3.0, 6.0) and t.params["settle_s"] == 2.5
                assert t.params["settle_ramp_s"] == 1.0
    rl = G.phase4_cruise_tasks()[0][2]()
    assert rl.max_iterations == 175 and rl.algorithm.actor_freeze_updates == 25 and rl.algorithm.learning_rate == 1e-5

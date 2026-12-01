"""Arm 8 (design review): explicit high-payload uneven courses + sprint rehearsal on the measured Stab2 env."""


def test_arm8_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm8_env_cfg as a8

    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm8"
    cfg = load_env_cfg(name)
    gen = cfg.scene.terrain.terrain_generator
    assert a8.LOADED in gen.sub_terrains and gen.sub_terrains[a8.LOADED].proportion == 0.20
    tw = cfg.commands["twist"]
    assert tw.dash_terrains == ("flat", a8.LOADED) and tw.dash_frac_by_terrain[a8.LOADED] == 1.0
    assert tw.dash_full_target and tw.terrain_target_caps == {}          # target = observed command
    assert "terrain_target_caps" not in cfg.curriculum
    exam = cfg.curriculum["speed_levels"].params
    assert exam["x_min"] == exam["x_max"] == 6.0
    assert {"arm8_lane_exit", "arm8_finish"} <= set(cfg.terminations)
    assert cfg.terminations["arm8_finish"].time_out
    assert cfg.events["leg_motor_law"].params["exact_frac"] == 1.0
    for e in ("push_force", "yaw_moment"):
        assert cfg.events[e].params["exclude_attr"] == "_xt_pure"
    assert not any(n.startswith("leg_contact") or n == "self_contact" for n in cfg.terminations)   # contacts stay penalties
    rl = load_rl_cfg(name).algorithm
    assert rl.schedule == "fixed" and rl.learning_rate == 3e-6 and rl.estimator_learning_rate == 0.0
    assert rl.actor_freeze_updates == 15
    play = load_env_cfg(name, play=True)
    assert a8.LOADED not in play.scene.terrain.terrain_generator.sub_terrains

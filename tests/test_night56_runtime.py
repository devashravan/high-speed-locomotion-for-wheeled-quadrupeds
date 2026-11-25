import pytest
import torch


@pytest.mark.parametrize("suffix", ["Night56", "Night56Trot"])
def test_nominal_law_and_all_terrain_dash_wiring(suffix):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    import xterra_loco.mjlab.tasks  # noqa: F401

    cfg = load_env_cfg(f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-{suffix}")
    cfg.seed = 42
    cfg.scene.num_envs = 128
    cfg.scene.terrain.terrain_generator.num_rows = 2
    tw = cfg.commands["twist"]
    # Exercise the lane on every spawn type and the gait mask immediately.
    tw.dash_frac_by_terrain = dict.fromkeys(tw.dash_terrains, 1.0)
    cfg.curriculum["speed_levels"].params["x_min"] = 4.0
    env = ManagerBasedRlEnv(cfg, device="cuda:0" if torch.cuda.is_available() else "cpu")
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (128, 360)
        term = env.command_manager.get_term("twist")
        assert term.is_dash_env.all()
        assert len(env.scene.terrain.terrain_types.unique()) == len(tw.dash_terrains)
        laws = [a for a in env.scene["robot"].actuators if hasattr(a, "law_measured")]
        assert laws and all(a.law_measured.eq(1).all() and a.drive_offset.eq(0).all()
                            and a.brake_frac.eq(1).all() and a.derate_kp.eq(1).all() for a in laws)
        actions = torch.zeros(128, 16, device=env.device)
        for _ in range(20):
            _, reward, *_ = env.step(actions)
            assert reward.isfinite().all()
        score = env.reward_manager.get_term_cfg("gait_template").func
        assert score.totals[0] > 0 and score.totals.isfinite().all()
        assert score.totals[2] == 0  # standing cannot earn the gait reward
    finally:
        env.close()

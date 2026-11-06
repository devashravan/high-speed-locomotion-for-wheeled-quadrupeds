from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import dhav1w_phase3_teacher_env_cfg

ACTOR_NAMES = ["command", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "pose_commands"]


def test_teacher_group_layout():
    cfg = dhav1w_phase3_teacher_env_cfg()
    names = list(cfg.observations["teacher"].terms)
    assert names == ACTOR_NAMES + ["base_lin_vel", "foot_contact", "gait_clock"]
    assert cfg.observations["teacher"].history_length is None
    assert [cfg.observations["teacher"].terms[n].history_length for n in names] == [6] * 7 + [0] * 3
    assert list(cfg.observations["actor"].terms) == names[:7]  # actor untouched
    assert cfg.observations["actor"].history_length == 6
    assert all(t.history_length == 0 for t in cfg.observations["actor"].terms.values())


def test_teacher_rewards_and_command():
    cfg = dhav1w_phase3_teacher_env_cfg()
    assert "bound_gait" not in cfg.rewards and cfg.rewards["clock_gait"].weight == 1.0
    assert cfg.rewards["clock_gait"].params == {"sensor_name": "wheels_ground_contact", "v0": 3.2, "v1": 4.2}
    assert cfg.commands["gait_clock"].mode == "sample"
    play = dhav1w_phase3_teacher_env_cfg(play=True, clock_mode="fixed", fixed=("trot", 3.5, 0.45))
    assert play.commands["gait_clock"].mode == "fixed"
    assert play.commands["gait_clock"].fixed == ("trot", 3.5, 0.45)


def test_energy_relax_param():
    # _speed_relax stores the factor as the "_relax" param of the speed_relaxed wrapper.
    assert dhav1w_phase3_teacher_env_cfg().rewards["energy_eff"].params["_relax"] == 1.0
    assert dhav1w_phase3_teacher_env_cfg(energy_relax=0.5).rewards["energy_eff"].params["_relax"] == 0.5


def test_teacher_velocity_is_unscaled_and_play_has_no_noise():
    # The widened 9799 first layer expects the raw velocity (its estimator's target, scale 1) in
    # columns 360:363; the critic's copy of base_lin_vel is x2, which must not leak into the teacher.
    cfg = dhav1w_phase3_teacher_env_cfg()
    assert cfg.observations["teacher"].terms["base_lin_vel"].scale in (None, 1.0)
    assert cfg.observations["teacher"].terms["base_lin_vel"].params == {"sensor_name": "robot/imu_lin_vel"}
    assert cfg.observations["teacher"].enable_corruption is True
    play = dhav1w_phase3_teacher_env_cfg(play=True)
    assert play.observations["teacher"].enable_corruption == play.observations["actor"].enable_corruption is False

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
    assert "bound_gait" not in cfg.rewards and "clock_gait" not in cfg.rewards
    gate = {"v0": 3.2, "v1": 4.2}
    assert cfg.rewards["clock_swing_clear"].weight == 1.5
    assert cfg.rewards["clock_swing_clear"].params == {"height_sensor_name": "foot_terrain_patch", **gate}
    assert cfg.rewards["clock_swing_unload"].weight == 1.0
    assert cfg.rewards["clock_swing_unload"].params == {"sensor_name": "wheels_ground_contact", **gate}
    assert cfg.rewards["clock_stance_load"].weight == 0.5
    assert cfg.rewards["clock_stance_load"].params == {"sensor_name": "wheels_ground_contact", **gate}
    assert any(s.name == "foot_terrain_patch" for s in cfg.scene.sensors)
    assert cfg.commands["gait_clock"].mode == "sample"
    play = dhav1w_phase3_teacher_env_cfg(play=True, clock_mode="fixed", fixed=("gallop", 3.5, 0.65))
    assert play.commands["gait_clock"].mode == "fixed"
    assert play.commands["gait_clock"].fixed == ("gallop", 3.5, 0.65)


def test_teacher_samples_only_flight_gaits_by_default():
    cfg = dhav1w_phase3_teacher_env_cfg()
    assert sorted(cfg.commands["gait_clock"].gaits) == ["bound", "gallop"]
    assert sorted(dhav1w_phase3_teacher_env_cfg(gaits=("trot", "bound")).commands["gait_clock"].gaits) == ["bound", "trot"]


def test_teacher_critic_group_sees_the_clock():
    # The value function must see the clock the reward keys on; the student's "critic" group stays as is.
    cfg = dhav1w_phase3_teacher_env_cfg()
    critic, tc = cfg.observations["critic"], cfg.observations["teacher_critic"]
    assert list(tc.terms) == list(critic.terms) + ["gait_clock"]
    assert tc.terms["gait_clock"].params == {"command_name": "gait_clock"}
    assert tc.terms["gait_clock"].history_length in (0, None)
    assert tc.enable_corruption == critic.enable_corruption and tc.history_length == critic.history_length
    assert "gait_clock" not in critic.terms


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

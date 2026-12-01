"""Terminations backed by per-substep contact events."""


def episode_contact(env, sensor_name: str):
    return env.scene[sensor_name].touched.clone()

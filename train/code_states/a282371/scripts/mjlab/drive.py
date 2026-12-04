#!/usr/bin/env python3
"""Drive a trained policy with the keyboard in mjlab's native (local) viewer.

Same environment as ``play.py`` (MuJoCo-Warp, the play-mode env cfg, the
policy through the rsl_rl runner), shown in the local MuJoCo window instead of
the browser, with the twist command set from the keyboard:

    I / K   forward speed  +0.25 / -0.25 m/s   (range -1.0 .. 4.0)
    J / L   turn rate      +0.20 / -0.20 rad/s (left / right, range +-1.0)
    U / O   sideways       +0.10 / -0.10 m/s   (left / right, range +-0.5)
    F       full speed ahead (4.0 m/s, no turn)
    X       stop (all zero)

mjlab's own keys still work: Space pause, Enter reset, - / = sim speed,
R debug arrows, P reward plots, Right arrow single step (while paused).

    python scripts/mjlab/drive.py xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase2 \\
        --checkpoint-file logs/.../model_3500.pt --num-envs 1

Set ``XT_PLAY_FLAT=1`` for a flat plane instead of the terrain grid.
"""

import sys

import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.viewer.native import keys as K
from mjlab.viewer.native import viewer as native_viewer

from xterra_loco.mjlab.tasks.velocity.mdp import commands as xc

# Shared with the viewer thread: plain floats, written there, read by the env.
_CMD = [0.0, 0.0, 0.0]
_LIMITS = ((-1.0, 4.0), (-0.5, 0.5), (-1.0, 1.0))


def _clamp(i: int, v: float) -> float:
    lo, hi = _LIMITS[i]
    return round(min(max(v, lo), hi), 3)


def _on_key(key: int) -> None:
    steps = {K.KEY_I: (0, 0.25), K.KEY_K: (0, -0.25),
             K.KEY_U: (1, 0.10), K.KEY_O: (1, -0.10),
             K.KEY_J: (2, 0.20), K.KEY_L: (2, -0.20)}
    if key in steps:
        i, d = steps[key]
        _CMD[i] = _clamp(i, _CMD[i] + d)
    elif key == K.KEY_F:
        _CMD[:] = [4.0, 0.0, 0.0]
    elif key == K.KEY_X:
        _CMD[:] = [0.0, 0.0, 0.0]
    else:
        return
    print(f"[drive] command: vx={_CMD[0]:+.2f} m/s  vy={_CMD[1]:+.2f} m/s  "
          f"wz={_CMD[2]:+.2f} rad/s", flush=True)


# Every env step, after the command term's own update (resampling, heading
# control, standing envs), overwrite the command with the keyboard's.
_orig_compute = xc.XTerraVelocityCommand.compute


def _compute(self, dt: float) -> None:
    _orig_compute(self, dt)
    for i in range(3):
        self.vel_command_b[:, i] = _CMD[i]


xc.XTerraVelocityCommand.compute = _compute

# Hand the key handler to the native viewer that play.py constructs.
_orig_init = native_viewer.NativeMujocoViewer.__init__


def _init(self, env, policy, *args, **kwargs):
    kwargs.setdefault("key_callback", _on_key)
    _orig_init(self, env, policy, *args, **kwargs)


native_viewer.NativeMujocoViewer.__init__ = _init

if __name__ == "__main__":
    if "--viewer" not in sys.argv:
        sys.argv += ["--viewer", "native"]
    print(__doc__.split("mjlab's own keys")[0], flush=True)
    from mjlab.scripts.play import main

    main()

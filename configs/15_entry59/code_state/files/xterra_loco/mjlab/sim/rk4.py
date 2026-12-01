"""Expose Warp's RK4 integrator through mjlab 1.5's simulation configuration."""

from dataclasses import dataclass, replace
from typing import Literal

import mujoco
from mjlab.sim.sim import MujocoCfg


@dataclass
class RungeKuttaCfg(MujocoCfg):
    integrator: Literal["rk4"] = "rk4"

    def apply(self, model: mujoco.MjModel) -> None:
        # Delegate all shared solver/flag handling before the model goes to Warp.
        MujocoCfg.apply(replace(self, integrator="implicitfast"), model)
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4

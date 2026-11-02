"""VPIES actor + PPO (Ma et al., RA-L 2026, "VPIES: Variational Privileged
Information Encoder as Scaffold for Legged Locomotion Learning").

Pure torch / rsl-rl: nothing here imports mjlab, so the model and the
algorithm can be unit-tested without the simulator (``tests/test_vpies.py``).
The mjlab glue (env cfg, runner, task registration) lives under
``xterra_loco/mjlab``.
"""

from .model import VpiesActor  # noqa: F401
from .ppo import VpiesPPO  # noqa: F401

"""Register ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16`` (imported from ``phase15_tasks.py``).

Warm start from ``runs/p15_1000/model_1000.pt``. Knobs (env vars, read at registration), see
``docs/phase16.md``; all Phase15 ``XT15_*``, Phase14 ``XT14_*`` and Phase13 ``XT13_*`` knobs still
apply underneath.
``XT16_ITERS`` (6000), ``XT16_LR`` (1e-4), ``XT16_ENTROPY`` (0.0005), ``XT16_STD_LEG_MIN`` (0.20),
``XT16_LEG_V0`` (3.3 m/s), ``XT16_STROKE_W`` (2.5), ``XT16_FRONT_BACK`` (0.05 m),
``XT16_FRONT_BACK_FAST`` (0.12 m), ``XT16_FAST_V0`` / ``XT16_FAST_V1`` (4.5 / 5.5 m/s),
``XT16_BEHIND_W`` (-10), ``XT16_AVG_W`` (-10), ``XT16_AVG_BACK`` (0.05 m), ``XT16_AVG_TAU`` (0.4 s),
``XT16_REACH_W`` (3), ``XT16_REACH_MAX`` (0.15 m), ``XT16_LEVEL_SLOW_DEG`` (1), ``XT16_PAYLOAD`` (0.25),
``XT16_PAYLOAD_ROUGH`` (0.5), ``XT16_MAX_HEIGHT`` (0.10 m), ``XT16_SPRINT_IT`` (1500),
``XT16_BLEND_IT`` (2000), ``XT16_WARM_TERRAINS`` (Phase15's 10 names), ``XT16_SAVE_EVERY`` (100).
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase16_env_cfg import dhav1w_phase16_env_cfg
from .phase16_rl_cfg import Phase16Runner, dhav1w_phase16_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16",
    env_cfg=dhav1w_phase16_env_cfg(stage=_STAGE),
    play_env_cfg=dhav1w_phase16_env_cfg(play=True, stage=_STAGE),
    rl_cfg=dhav1w_phase16_runner_cfg(stage=_STAGE),
    runner_cls=Phase16Runner,
)

# Phase16b-16j (the submitted policy's lineage ends at Phase16j).
from . import phase16b_tasks  # noqa: E402,F401
from . import phase16c_tasks  # noqa: E402,F401
from . import phase16d_tasks  # noqa: E402,F401
from . import phase16e_tasks  # noqa: E402,F401
from . import phase16f_tasks  # noqa: E402,F401
from . import phase16g_tasks  # noqa: E402,F401
from . import phase16h_tasks  # noqa: E402,F401
from . import phase16i_tasks  # noqa: E402,F401
from . import phase16j_tasks  # noqa: E402,F401

# Later experimental phases register themselves only where their files are present.
import importlib.util as _ilu  # noqa: E402

if _ilu.find_spec(f"{__package__}.phase17_tasks") is not None:
    from . import phase17_tasks  # noqa: E402,F401

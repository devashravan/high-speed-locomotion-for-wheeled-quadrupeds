# Round 12 speed rewards

Import the terms from `xterra_loco.mjlab.tasks.velocity.mdp.speed_rewards`.

## Signatures

```python
def motor_operating_region(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor: ...

def touchdown_rim_match(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    command_name: str,
    v0: float = 3.0,
    v1: float = 3.5,
    wheel_radius: float = 0.086,
    max_mismatch: float = 2.0,
) -> torch.Tensor: ...

def wheel_brake_abs_spin(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    wheel_radius: float = 0.086,
    max_slip: float = 2.0,
) -> torch.Tensor: ...
```

## Phase4-Fast wiring

```python
from mjlab.managers.reward_manager import RewardTermCfg
from xterra_loco.mjlab.tasks.velocity.mdp import speed_rewards as sr

R["motor_operating_region"] = RewardTermCfg(
    func=sr.motor_operating_region, weight=-0.5, params=dict(sr.MOR_PARAMS),
)
R["touchdown_rim_match"] = RewardTermCfg(
    func=sr.touchdown_rim_match, weight=-1.0, params=dict(sr.RIM_MATCH_PARAMS),
)
R["wheel_brake"] = RewardTermCfg(
    func=sr.wheel_brake_abs_spin, weight=-0.001, params=dict(R["wheel_brake"].params),
)
```

The parameter dictionaries for the current Phase4-Fast config are equivalent to these literals.

```python
from mjlab.managers.scene_entity_config import SceneEntityCfg

leg_order = ("FL", "FR", "RL", "RR")
mor_params = {
    "asset_cfg": SceneEntityCfg(
        "robot", joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
    ),
}
wheel_params = {
    "sensor_name": "wheels_ground_contact",
    "site_cfg": SceneEntityCfg(
        "robot", site_names=tuple(f"{leg}_axle" for leg in leg_order), preserve_order=True
    ),
    "wheel_cfg": SceneEntityCfg(
        "robot", joint_names=tuple(f"{leg}_wheel_joint" for leg in leg_order), preserve_order=True
    ),
    "command_name": "twist_target",
    "v0": 3.0,
    "v1": 3.5,
}
touchdown_params = {**wheel_params, "wheel_radius": 0.086, "max_mismatch": 2.0}
wheel_brake_params = {**wheel_params, "max_slip": 2.0}
```

MOR reconstructs the derated PD plus feedforward request from the current entity targets and joint state. These are the policy targets upstream of mjlab's actuator delay buffer. It compares that request with the output of the active actuator law. The measured branch uses the scattered, scaled, joint-side stall torque for normalization. Both wheel terms use signed wheel-body spin, which includes wheel, thigh, calf and the trunk's angular velocity projected onto the axle. Touchdown uses heading-forward axle speed. Braking keeps the inherited base-frame speed projection and contact-force weighting. Both gates use Track2's terrain-capped `twist_target`.

## CPU tests

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONPATH = 'D:\inter iit\own-fast'
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe' -m pytest -p no:cacheprovider tests/test_speed_rewards.py
```

```text
============================= test session starts =============================
platform win32 -- Python 3.12.13, pytest-9.2.0, pluggy-1.7.0
rootdir: D:\inter iit\own-fast
configfile: pyproject.toml
plugins: anyio-4.16.0, platformdirs-4.14.2, typeguard-4.6.0
collected 6 items

tests\test_speed_rewards.py ......                                       [100%]

============================== warnings summary ===============================
..\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Lib\site-packages\torch\jit\_script.py:1488: 35 warnings
  D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Lib\site-packages\torch\jit\_script.py:1488: DeprecationWarning: `torch.jit.script` is deprecated. Please switch to `torch.compile` or `torch.export`.
    warnings.warn(

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================= 6 passed, 35 warnings in 8.12s ========================
```

A CPU configuration check also bound the three reward signatures, resolved the robot selectors, and checked the command and contact sensor setup.

```text
motor_operating_region: signature and scene selectors verified; weight=-0.5
touchdown_rim_match: signature and scene selectors verified; weight=-1.0
wheel_brake: signature and scene selectors verified; weight=-0.001
```

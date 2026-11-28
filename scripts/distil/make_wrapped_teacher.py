"""Wrap a trained DHAV-1W policy in fixed, observation-only corrections and save it as a TorchScript teacher.

    python scripts/distil/make_wrapped_teacher.py <policy_jit.pt> <out_jit.pt> [--set key=value ...] [--preset NAME]

The wrapper (DISTIL_PROGRESS.md §8) takes the actor's own input (12 frames, term-major, oldest -> newest; 60 values
per frame: command 3, base_ang_vel x0.25 3, projected_gravity 3, joint_pos rel 16, joint_vel x0.05 16, last action
16, pose command 3), calls the policy, and edits its 16 raw actions. Nothing is learned and every edit is a function
of the observation only, so a student can copy it exactly (the "no hidden flag" rule of the teacher-student note).
Every gain at 0 (or a clamp at its "off" value) leaves that edit out; ``--preset identity`` returns the policy itself.

Edits, in the order they are applied (joint angles are position TARGETS, target = a * scale + default):

* ``pitch_*`` sprint lean: above ``pitch_v_lo -> pitch_v_hi`` commanded vx, the front calves extend by
  ``ff + gain * (pitch - target)`` (capped at ``pitch_cap`` rad, never negative) and the rear calves fold by
  ``pitch_rear_ratio`` of that; the rear thighs fold by ``pitch_rear_thigh_ratio`` of it (sits the trunk back, as
  10800 and clear_6800 do). Pitch is asin(g_x) of the observed gravity averaged over the newest ``pitch_frames``
  frames (positive = nose-down).
* ``crouch_*`` low-speed start: for commanded vx between 0.3 and ``crouch_v_lo`` (fading out by ``crouch_v_hi``),
  rear thigh targets <= ``crouch_rear_thigh_max``, rear calf targets >= ``crouch_rear_calf_min``, front thigh targets
  >= ``crouch_front_thigh_min``.
* ``roll_*`` wheels-only cruise: for commanded vx <= ``roll_v_full`` (fading out by ``roll_v_zero``), small yaw and
  lateral commands, and once the wheels turn at ``roll_ratio_lo -> roll_ratio_hi`` of the commanded speed (wheel
  speed x radius / vx), leg actions are pulled toward their mean over the 12-frame history (the stride is damped out,
  the average posture stays) and the wheel targets are raised to at least ``roll_wheel_margin`` x vx / r.
* ``knee_*`` calf speed governor: a calf turning faster than ``knee_v1`` rad/s has the part of its target that
  drives it further in that direction scaled down, to 0 at ``knee_v2``.
* ``yaw_*`` yaw-rate feedback on the wheels: right wheels + / left wheels - ``gain * (wz_cmd - wz) * half_track / r``
  rad/s (capped at ``yaw_cap``), for |vx_cmd| >= ``yaw_vmin``.
* ``hip_*`` front-hip splay in fast turns: for |wz_cmd| >= 0.3 and vx_cmd >= 3 (linear fades), front hip targets
  are kept within ``hip_out_max`` rad outward.
"""

from __future__ import annotations

import argparse
import json
import os

import torch

H = 12
DIMS = (3, 3, 3, 16, 16, 16, 3)
OFF = [0]
for _d in DIMS:
    OFF.append(OFF[-1] + H * _d)
CMD, ANGV, GRAV, QPOS, QVEL, ACT, POSE = OFF[:7]
OBS_DIM = OFF[7]
LEG = [i for i in range(16) if i % 4 != 3]
WHEEL = [3, 7, 11, 15]
SCALE = [0.125, 0.25, 0.25, 5.0] * 4
DEFAULT = [0.0, 0.65, -1.44, 0.0] * 2 + [0.0, 0.87, -1.37528, 0.0] * 2  # deploy.yaml default_joint_pos (rear legs differ)
WHEEL_RADIUS = 0.086

PARAMS: dict[str, float] = {
    # sprint lean
    "pitch_v_lo": 4.5, "pitch_v_hi": 5.0, "pitch_target_deg": 1.5, "pitch_ff": 0.0, "pitch_gain": 0.0,
    "pitch_cap": 0.15, "pitch_rear_ratio": 0.5, "pitch_rear_thigh_ratio": 0.0, "pitch_frames": 3.0,
    # low-speed start crouch
    "crouch_v_lo": 3.8, "crouch_v_hi": 4.5, "crouch_rear_thigh_max": 9.0, "crouch_rear_calf_min": -9.0,
    "crouch_front_thigh_min": -9.0,
    # wheels-only cruise
    "roll_v_full": 3.0, "roll_v_zero": 3.4, "roll_ratio_lo": 0.75, "roll_ratio_hi": 0.9, "roll_wz_max": 0.5,
    "roll_vy_max": 0.3, "roll_leg_damp": 0.0, "roll_wheel_margin": 0.0,
    # calf speed governor
    "knee_v1": 99.0, "knee_v2": 100.0,
    # yaw-rate feedback
    "yaw_gain": 0.0, "yaw_half_track": 0.18, "yaw_cap": 4.0, "yaw_vmin": 0.5,
    # front-hip splay in fast turns
    "hip_out_max": 9.0,
}

PRESETS: dict[str, dict[str, float]] = {
    "identity": {},
    "v1": {
        "pitch_ff": 0.06, "pitch_gain": 1.0,
        "crouch_rear_thigh_max": 0.95, "crouch_rear_calf_min": -1.35, "crouch_front_thigh_min": 0.45,
        "roll_leg_damp": 1.0, "roll_wheel_margin": 1.05,
        "knee_v1": 9.5, "knee_v2": 11.0,
        "yaw_gain": 1.0,
        "hip_out_max": 0.18,
    },
    # DISTIL_PROGRESS.md §8: per-edit ablation on v2 11800 kept pitch (rear-thigh form), crouch and hip; roll sank the
    # 3 m/s start (0.386 m), the knee governor cost 2.3 s of dash, yaw had no effect (wheels on their torque line).
    # No rear-calf clamp in the crouch: it pitched the 3 m/s uneven run to +11.7 deg (v2 11800: +5.7).
    # Fixed lean, no pitch feedback: feedback on the 60 ms (or 240 ms) pitch reacted to bumps and tipped the robot on
    # rough ground (alone: 5 / 10 rough runs failed, 2 falls; v2 11800: 3, 0). Lean 0.03: 6 m/s pitch +5.0 -> +1.4 deg,
    # dash 18.42 -> 18.73 s, rough runs 3 / 10 failed, 0 falls, mean peak tilt 16.0 -> 11.7 deg (§8.6).
    "v2": {
        "pitch_ff": 0.03, "pitch_gain": 0.0, "pitch_rear_ratio": 0.5, "pitch_rear_thigh_ratio": 1.0,
        "crouch_rear_thigh_max": 0.95, "crouch_front_thigh_min": 0.45,
        "hip_out_max": 0.18,
    },
}


def _ramp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """0 at ``lo``, 1 at ``hi`` (either order), linear between."""
    if hi == lo:
        return (x >= hi).float()
    return torch.clamp((x - lo) / (hi - lo), 0.0, 1.0)


class WrappedTeacher(torch.nn.Module):
    def __init__(self, policy: torch.nn.Module, p: dict[str, float]):
        super().__init__()
        self.policy = policy
        self.register_buffer("scale", torch.tensor(SCALE))
        self.register_buffer("default", torch.tensor(DEFAULT))
        self.register_buffer("leg_idx", torch.tensor(LEG, dtype=torch.long))
        self.register_buffer("wheel_idx", torch.tensor(WHEEL, dtype=torch.long))
        self.h = H
        self.r = WHEEL_RADIUS
        self.o_cmd, self.o_angv, self.o_grav, self.o_qpos, self.o_qvel, self.o_act = CMD, ANGV, GRAV, QPOS, QVEL, ACT
        for k, v in p.items():
            setattr(self, k, float(v))

    def _newest(self, obs: torch.Tensor, off: int, d: int, n: int = 1) -> torch.Tensor:
        """Mean of the newest ``n`` frames of the term at ``off`` (width ``d``)."""
        h = self.h
        x = obs[:, off: off + h * d].reshape(obs.shape[0], h, d)
        return x[:, h - n:, :].mean(dim=1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        a = self.policy(obs)
        h = self.h
        cmd = self._newest(obs, self.o_cmd, 3)
        vx, vy, wz_cmd = cmd[:, 0], cmd[:, 1], cmd[:, 2]
        g = self._newest(obs, self.o_grav, 3, 3)
        wz = self._newest(obs, self.o_angv, 3, 3)[:, 2] / 0.25
        q = self._newest(obs, self.o_qpos, 16) + self.default  # biased encoder angles, wheels meaningless
        dq = self._newest(obs, self.o_qvel, 16) / 0.05
        hist = obs[:, self.o_act: self.o_act + h * 16].reshape(obs.shape[0], h, 16)

        th = (a * self.scale + self.default).clone()  # position targets (legs); wheel velocity targets
        # 1. sprint lean
        s_p = _ramp(vx, self.pitch_v_lo, self.pitch_v_hi)
        g_p = self._newest(obs, self.o_grav, 3, int(self.pitch_frames))
        pitch = torch.asin(torch.clamp(g_p[:, 0], -1.0, 1.0))
        dp = torch.clamp(self.pitch_ff + self.pitch_gain * (pitch - self.pitch_target_deg * 3.14159265 / 180.0),
                         0.0, self.pitch_cap) * s_p
        for i in (2, 6):
            th[:, i] = th[:, i] + dp
        for i in (10, 14):
            th[:, i] = th[:, i] - self.pitch_rear_ratio * dp
        for i in (9, 13):
            th[:, i] = th[:, i] + self.pitch_rear_thigh_ratio * dp
        # 2. low-speed start crouch
        s_c = _ramp(vx, self.crouch_v_hi, self.crouch_v_lo) * _ramp(vx, 0.2, 0.3)
        for i in (9, 13):
            th[:, i] = th[:, i] + s_c * (torch.clamp(th[:, i], max=self.crouch_rear_thigh_max) - th[:, i])
        for i in (10, 14):
            th[:, i] = th[:, i] + s_c * (torch.clamp(th[:, i], min=self.crouch_rear_calf_min) - th[:, i])
        for i in (1, 5):
            th[:, i] = th[:, i] + s_c * (torch.clamp(th[:, i], min=self.crouch_front_thigh_min) - th[:, i])
        # 3. wheels-only cruise
        wheel_v = dq.index_select(1, self.wheel_idx).mean(dim=1) * self.r
        ratio = wheel_v / torch.clamp(vx, min=0.3)
        s_r = (_ramp(vx, self.roll_v_zero, self.roll_v_full) * _ramp(vx, 0.3, 0.5)
               * _ramp(ratio, self.roll_ratio_lo, self.roll_ratio_hi)
               * _ramp(wz_cmd.abs(), self.roll_wz_max + 0.2, self.roll_wz_max)
               * _ramp(vy.abs(), self.roll_vy_max + 0.2, self.roll_vy_max))
        leg_mean = hist.mean(dim=1) * self.scale + self.default
        k = (s_r * self.roll_leg_damp).unsqueeze(1)
        th_leg = th.index_select(1, self.leg_idx)
        th = th.index_copy(1, self.leg_idx, th_leg + k * (leg_mean.index_select(1, self.leg_idx) - th_leg))
        if self.roll_wheel_margin > 0.0:
            floor = self.roll_wheel_margin * vx / self.r
            for i in (3, 7, 11, 15):
                th[:, i] = th[:, i] + s_r * (torch.maximum(th[:, i], floor) - th[:, i])
        # 4. calf speed governor
        for i in (2, 6, 10, 14):
            d = th[:, i] - q[:, i]
            f = _ramp(dq[:, i].abs(), self.knee_v2, self.knee_v1)
            same = (d * dq[:, i] > 0.0).float()
            th[:, i] = q[:, i] + d * (same * f + (1.0 - same))
        # 5. yaw-rate feedback on the wheels
        if self.yaw_gain != 0.0:
            dv = torch.clamp(self.yaw_gain * (wz_cmd - wz) * self.yaw_half_track / self.r,
                             -self.yaw_cap, self.yaw_cap) * _ramp(vx.abs(), self.yaw_vmin - 0.2, self.yaw_vmin)
            th[:, 3] = th[:, 3] - dv
            th[:, 11] = th[:, 11] - dv
            th[:, 7] = th[:, 7] + dv
            th[:, 15] = th[:, 15] + dv
        # 6. front-hip splay in fast turns
        s_h = _ramp(wz_cmd.abs(), 0.2, 0.4) * _ramp(vx, 2.5, 3.5)
        th[:, 0] = th[:, 0] + s_h * (torch.clamp(th[:, 0], max=self.hip_out_max) - th[:, 0])  # FL: outward +q
        th[:, 4] = th[:, 4] + s_h * (torch.clamp(th[:, 4], min=-self.hip_out_max) - th[:, 4])  # FR: outward -q

        return (th - self.default) / self.scale


def build(policy_path: str, params: dict[str, float]) -> torch.jit.ScriptModule:
    base = torch.jit.load(policy_path, map_location="cpu").eval()
    p = dict(PARAMS)
    unknown = set(params) - set(p)
    if unknown:
        raise SystemExit(f"unknown parameters: {sorted(unknown)}")
    p.update(params)
    return torch.jit.script(WrappedTeacher(base, p).eval())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("out")
    ap.add_argument("--preset", default="identity", choices=sorted(PRESETS))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    params = dict(PRESETS[args.preset])
    for kv in args.set:
        k, v = kv.split("=", 1)
        params[k] = float(v)
    m = build(args.policy, params)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    m.save(args.out)
    full = dict(PARAMS)
    full.update(params)
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump({"policy": os.path.abspath(args.policy), "preset": args.preset, "params": full}, f, indent=1)
    x = torch.zeros(4, OBS_DIM)
    base = torch.jit.load(args.policy, map_location="cpu").eval()
    print(f"saved {args.out}; zero-obs max |wrapped - policy| = {float((m(x) - base(x)).abs().max()):.4f}")


if __name__ == "__main__":
    main()

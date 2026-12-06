"""Lean batteries (6 Dec 2026, owner: drop the cases that only add evaluation time).

Measured on 12 full batteries (m38a, F6, d1b, m36b, e1, m40, p47a / c / d, p49a / b / d): these run_limits groups never
gave a fall or contact to any policy, and their speed only follows the delay sweep; or they are outside the owner's scope
(hardware latency <= 15-16 ms, 20 ms margin; no long grass). The runners skip them unless given --all; summaries of
older labels are unchanged.
  run_limits: legtq@, kd@0, mu@, bias@, gyro@, tilt@, roll@, spread@, cmd@, turn@0, rand@, side@, wheelW@, noise@0,
              goalm@ (same ranking as goal@), and delay-sweep levels 25 / 30 / 40 / 50 ms
  run_gate / run_multiseed: cases at 30 / 40 ms
  run_grass_battery: the long-grass surface
Kept: delay 0-20 ms, sensor delay, motor speed, kp, kd at 20 ms, payload, noise at 20 ms, soft ground, stops, knee-driver
cells, goal cells, turns at 20 ms, uneven / blocks / steps / slopes, pushes, the 120 random robots.
"""
import re

_LIMITS_GROUPS = re.compile(r"^(legtq@|kd@0|mu@|bias@|gyro@|tilt@|roll@|spread@|cmd@|turn@0|rand@|side@|wheelW@|"
                            r"noise@0|goalm@)")
_LIMITS_LAT = re.compile(r"^lat(25|30|40|50)_")
_OVER_20MS = re.compile(r"lat(30|40)")


def keep_limits(group: str, name: str) -> bool:
    return not _LIMITS_GROUPS.match(group) and not _LIMITS_LAT.match(name)


def keep_gate(name: str) -> bool:
    return not _OVER_20MS.search(name)


def keep_grass(name: str) -> bool:
    return "_long_" not in name

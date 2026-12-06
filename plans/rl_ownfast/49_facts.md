# 49 facts: 10 kg held speed on a football ground (6 Dec 2026)

## Owner's goal and conditions

- **Goal:** held speed above **5.0-5.2 m/s with a 10 kg payload** on a football-ground-like surface (short, possibly wet
  grass), at the hardware latency (15-16 ms end to end, 20 ms margin). Sim-to-real gaps, derating and robustness
  covered, **no self-contacts, no falls**.
- **Passing conditions, unchanged:**
  - gains in held and mean speed;
  - robustness at or above m38a @7595's exact numbers (plan 47 gates, including the knee-driver cells added by plan 48);
  - posture and stance not compromised;
  - no kp / kd work, no long grass, no field-specific overfitting.
- **Method rules from earlier plans:**
  - a teacher = the base wrapped with an observation-only correction, screened as a closed-loop policy first, then
    distilled with the robust base as copy anchor (proven: F5/F6, p47);
  - reward-only changes do nothing while the copy term dominates (plans 41-44);
  - no architecture or deploy-contract change (actor observations, action scales and clips fixed).

## New measurement: goal cells (`run_limits --groups goal@`)

- 10 kg on the trunk top at the rear corner, centre or front corner;
- firm dry ground (mu 0.8), or wet short turf (solref 0.04 1.5, rolling 0.015, mu 0.45);
- 15 / 20 ms latency, D33 + N35 wheel plants, 2 seeds;
- command 7 dash, 100 m.

Held m/s (min over cells) and 100 m s, falls / contacts. 12 runs per surface and latency.

| Policy | Firm 15 ms | Firm 20 ms | Wet turf 15 ms | Wet turf 20 ms | Wet turf, front load, 20 ms |
|---|---|---|---|---|---|
| m38a @7595 | 5.06 (4.90), 21.6 | 4.95 (4.78), 21.9 | 4.61 (3.59), 24.3 | 4.54 (3.61), 24.3 | 4.17 (3.61) |
| p47c @7794 | 5.12 (4.96), 21.2 | 5.00 (4.84), 21.5 | 4.76 (4.11), 23.4 | 4.70 (4.31), 23.5 | 4.56 |
| p47e @7900 | 5.15 (5.01), 21.0 | 5.04 (4.87), 21.4 | 4.84 (4.37), 22.9 | 4.75 (4.39), 23.0 | 4.62 |
| F6 @299 | 5.44 (5.28), 19.7 | 5.43 (5.26), 19.7 | 5.11 (4.77), **2 F 2 C** | 5.05 (4.57), **3 F 4 C** | 4.89, falls |
| d1b @199 | 5.44 (5.25), 0 F 2 C | 5.42 (5.22), 0 F 2 C | 5.08 (4.68), **4 F 5 C** | 5.01 (4.60), **4 F 4 C** | 4.84, falls |

- **The m38a line never falls or touches in these cells. The d1b line is 0.3-0.4 m/s faster but falls on wet turf with
  a front or middle load.**
- Wet turf costs a 10 kg robot 0.3-0.45 m/s of held speed, and the front load another 0.3-0.5 m/s on m38a. Unloaded,
  turf costs about nothing (grass battery: m38a dry firm 5.98, wet turf 6.04).
- The goal gap for the safe line: p47e at about 4.75-4.84 on wet turf against the 5.0-5.2 target, i.e. **+0.25 to
  +0.45 m/s**. The worst case, front load on turf, needs about +0.4-0.6.

## The p47 students (plan 47, distilled into m38a)

Teachers are observation-only wrappers:
- wv2 = wheel-speed observation +2 rad/s when the command is above 5;
- c = wv2 + 15 % F6 thigh / calf residual.

Labels apply only on straight rows with command above 5 on the flat tile, loaded or not. Every other row is held to
m38a at λ 1000.

| | m38a | p47a (wv2) | p47c (c) | p47e (c, continued, teacher weight 2) |
|---|---|---|---|---|
| unloaded 100 m, 0 / 15 / 20 ms | 18.50 / 18.79 / 19.19 | 18.31 / 18.66 / 19.06 | 18.07 / 18.43 / 18.85 | 18.01 / 18.37 / 18.81 |
| payload 2.5-12.5 kg mean, 0 / 20 ms | 22.33 / 22.07 | 21.83 / 21.21 | 21.40 / 20.94 | 20.66 / 20.78 |
| random robots: unloaded F / C, loaded F / C | 0/4, 3/5 | 0/6, 2/6 | 1/6, 2/8 | 0/5, 3/8 |
| delay sweep 0-50 ms, F / C | 0 / 3 | 0 / 3 | 1 / 4 | 0 / 6 |
| knee-driver cells, F / C | 0 / 0 | – | – | 0 / 1 |

- λ 300 = λ 1000 (PPO adds nothing).
- The students take up about 60 % of the teacher's unloaded gain; the continuation with weight 2 takes up more of the
  payload gain.
- Full batteries for the arms are still finishing (gate, grass, multi-seed, slopes).

## Diagnosis available

1. **m38a's sprint is keyed to its observed wheel speed** (plan 47 probes). Showing it +4 rad/s cut the 10 kg dash at
   0 ms from 24.4 to 21.3 s (time to 4 m/s 10.1 → 3.3 s). On loaded wet turf the wheels turn slower again (rolling
   load, slip), so the key unlocks even later. The front-load-on-turf cell is the worst.
2. **Larger constant offsets** (wv3 / wv4 / wv6) added falls in the plan 47 screen (delay, random robots, uneven).
   A constant offset overshoots on firm, unloaded ground.
3. **The d1b line has no wheel key** and keeps about 5.0-5.1 on loaded turf, but its gait falls on a front load on
   turf and has many random-robot contacts. Its raw labels on m38a rows were rejected in plan 47 (gait mismatch).
4. **The knee stop (plan 48)** is part of the bounding gait of every model. Avoiding it costs more than an assumed stop
   derating would. The m38a line degrades without falls.

## Tools

- `eval_critic/`:
  - `wvel_wrap.py` (constant wheel offset);
  - `blend_wrap.py` (bounded donor residual);
  - `launch_wrap.py` (pitch-feedback launch);
  - `knee_wrap.py`;
  - `compare_policies.py`;
  - `run_limits.py` groups `goal@`, `drv@`, `pl@`, `mc` and others.
- Trainer: W33 chain (`scripts/rl_ownfast/w33.env`, arms p47*):
  - `XT_W33_FLAT_LOADED` puts teacher rows on loaded robots;
  - `wheel_rolling_dr` and `leg_motor_dr` exist in `domain_randomization.py`. The W33 task already uses `leg_motor_dr`
    (plan 41 arms). Rolling-resistance DR is used only by the R43 task. mjlab cannot randomise geom solref.

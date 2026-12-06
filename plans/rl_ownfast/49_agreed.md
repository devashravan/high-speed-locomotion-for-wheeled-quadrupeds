# 49: 10 kg held speed on a football ground, agreed plan (Claude + Codex, 6 Dec 2026)

## Sources

- Facts: `49_facts.md`.
- Codex's independent plan (round 1, a Codex run). Round 2 was the reconciliation in the Codex helper session; the
  helper answered from its own reading, without a new Codex run.
- Claude's probe of the adaptive wheel-observation offset (below).

## Probe (local, D33, seed 0; wet turf = mu 0.45, solref 0.04 1.5, rolling 0.015, 10 kg; held m/s)

`eval_critic/wadapt_wrap.py`: offset = clamp(gain × (w_ref − mean observed wheel speed over 6 frames), 0, o_max), while
the command is above 5.

| | Turf, front load, 15 / 20 ms | Turf, mid load, 15 / 20 ms | Unloaded firm, 0 / 20 ms |
|---|---|---|---|
| m38a | 3.65 / 3.63 | 4.71 / 4.63 | 5.77 / 5.46 |
| m38a + a32 (w_ref 32, gain 1, o_max 4) | **4.68 / 4.64** | 5.00 / 4.79 | 5.86 / 5.50 |
| p47e @7993 | 4.40 / 4.46 | 4.95 / 4.76 | 6.00 / 5.60 |
| p47e + a32 | **4.74 / 4.74** | **5.11 / 4.95** | 6.11 / 5.64 |

- The observed sprint wheel speed is 28-31 rad/s in every condition, below the 33-35 rad/s plant, because of slip and
  rolling resistance. So **a32 acts as a +1 to +4 rad/s bias, not a true lag detector** (Codex round 2). It has to be
  checked like a constant offset: front-load turf and unloaded firm, at both latencies.
- **Even F6 (no wheel key) holds only 4.89 m/s in the front-load turf cell.**
- MuJoCo rolling friction is a length: 0.015 m on a 0.086 m wheel is a rolling coefficient of about 0.17, and the MJCF
  default 0.01 is about 0.12. **The wet-turf cell is pessimistic.** A second point at 0.0125 is added (`goalm@`).

## Stage 1: teacher screen (running, `logs/p49_screen.log`)

**Teachers** (all `runs/m49_wrappers/`):
- m38a + a32;
- p47e + a32;
- p47e + a33;
- p47e + a32 + 15 % F6 thigh / calf residual.

**Groups:** goal@, delay, payload, stops, random robots, soft ground, uneven ground, knee-driver cells.

**Selection:**
- judge on the whole screen, not on goal@ alone;
- if two teachers tie, take the simpler one (no F6 residual);
- a teacher that misses m38a's robustness caps may still label flat straight rows, but is never promoted.

## Stage 2: distillation (W33, `scripts/rl_ownfast/w33.env` arms p49a-d)

**Common settings:**
- copy anchor m38a @7595, λ 1000, copy cuts 1.0;
- teacher rows: flat, straight (|yaw| < 0.1), command > 5, loaded or not; m38a labels everywhere else;
- teacher weight 2, ramp 30, LR 1e-5, 200 updates, screens every 25;
- resolved settings printed at launch.

| Arm | Start | Teacher | Rolling DR (`XT_W33_ROLL`) |
|---|---|---|---|
| p49a | p47e @7993 | winner | none |
| p49b | p47e @7993 | winner | 40 % of robots at U(0.01, 0.02), the rest at 0.01 |
| p49c | m38a @7595 | winner | as p49b |
| p49d (control) | p47e @7993 | none | as p49b |

- p49d isolates the effect of the rolling DR.
- p49c also gets a screen at update 100. If it has not reached p47e's level by 200, it is not extended.
- The first p49b / p49c screen checks unloaded firm speed for regressions.

**Not changed:** no extra loaded-row scheduling (the W33 payload events already load about 30 % of the robots,
10 kg front cases included), no friction change, no wet-contact (solref) training (mjlab cannot randomise it), λ 1000
only.

## Promotion bars

- **Hard bars:**
  - plan 47 gates at m38a's exact caps, including the knee-driver cells, posture and stance;
  - zero falls and zero self-contacts in every goal run.
- **Goal cells:**
  - wet-turf held speed means of at least **5.0 at 15 ms** and **4.9 at 20 ms** (stretch 5.2);
  - **front-load turf cells at least p47e + a32 minus 0.1** (about 4.64 at 20 ms), with a clear gain over p47e;
  - no goal cell below the base (p47e);
  - firm goal cells at least 5.15 at 20 ms;
  - the same check at rolling 0.0125 (`goalm@`).
- **Confirmation:** 6-seed recheck, then fresh seeds. Keep m38a / p47e if nothing passes.
- **Ceiling:** a wrapper cannot be deployed (`final.pt` must be the network the committed code builds), so distillation
  is the route, and the wrapper-only numbers are the ceiling against which students are judged.

## Not doing

- raw F6 / d1b labels;
- a constant +4-6 offset;
- global copy release;
- reward-only tuning;
- knee-stop avoidance (plan 48);
- λ 300.

## For the owner

- The goal bars on wet turf are set relative to what our policies and F6 reach, not to an absolute 5.0 in every cell.
  F6 itself holds 4.89 with a front load on this turf model.
- The turf model's rolling resistance is pessimistic. Real mown grass is probably between the 0.0125 and 0.01 points.

## Change at launch (6 Dec, 13:10): teacher rows only above command 6.5

**What the p47 full batteries showed:** every wheel-offset student under-tracks in the mid band. Gate mid rms:

| Policy | 0 / 20 ms | Error at commands 4.5 / 5.0 / 5.5 (0 ms) |
|---|---|---|
| m38a | 0.272 / 0.221 | −0.25 / −0.37 / −0.50 |
| p47c | 0.349 / 0.301 | −0.32 / −0.49 / −0.66 |
| p47d (control) | 0.264 / 0.207 | – |

That breaks plan 47's cap (≤ 0.28 / 0.24 / 0.22).

**Cause:** the blind policy partly judges its own speed from the observed wheel speed. Showing it faster wheels makes it
ease off below its target. In a full-throttle dash it only unlocks the sprint.

**Change:**
- p49a-c restarted with the teacher gate at command 6.5 (`XT_D2_P_CX=6.5`, teacher `p47e_a32_g65.pt` = the same
  wrapper with cx 6.5). The mid band stays held to m38a.
- p49d (no teacher) kept running. It also shows whether p47e's inherited mid-band bias relaxes under the m38a copy.
- The mid-band test (`run_gate --groups mid`) now runs on every screened checkpoint (`logs/p49_mid.log`).
- The p47 students (p47a / c / e) fail the mid-rms cap. They are not promotable as they stand.

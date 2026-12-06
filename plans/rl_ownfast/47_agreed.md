# 47: raise m38a @7595's held and mean speed, keeping its robustness (Claude + Codex, 6 Dec 2026)

## Sources

- Facts: `47_facts.md`. Identical batteries for m38a, F6, d1b and m36b, plus the held / launch split.
- Codex's independent plan: summarised below. It received the facts file only.
- Claude's probes:
  - **Command shift** (`eval_critic/cmd_wrap.py`): showing m38a +0.5 / +1.0 m/s on straight commands ≥ 5 changes
    nothing. It does not hold back on the command.
  - **Wheel-observation offset** (`eval_critic/wvel_wrap.py`): showing m38a its wheels +2 / +4 rad/s faster on
    straight commands ≥ 5 unlocks its own sprint. D33, seed 0:

    | Cell | m38a | +4 rad/s | Time to 4 m/s, m38a → +4 rad/s |
    |---|---|---|---|
    | 0 ms | 18.86 s | **18.17** | 2.12 → 1.84 s |
    | 15 ms | 19.20 | **18.70** | 1.96 → 1.68 |
    | **10 kg, 0 ms** | 24.44 | **21.25** | **10.14 → 3.30** (launch loss 4.25 → 1.78 s) |
    | N35 20 ms | 18.69 | 18.68 (no change) | |

## Diagnosis (agreed)

1. **m38a's sprint and launch are keyed to its observed wheel speed** (MoE-line rule teachers, as found for m22 in plan
   39).
   - On the 33-35 rad/s wheel it barely reaches the wheel speeds its rules expect.
   - With 10 kg the wheels spin up slowly, so it takes about 10 s to reach 4 m/s.
   - This explains the loaded launch (+1.95 s launch loss vs F6) and part of the unloaded gap.
2. **The delay loss on the N plant at 20 ms is not explained by the wheel key** (no change with the offset). Codex's
   hypothesis: delay shifts touchdown timing and cuts the impulse per bound. This needs the per-joint / stride logging
   Codex listed, and the F6 residual is the candidate fix.
3. **Mid-band under-tracking** (rms 0.28 vs F6 0.15): probably inherited command attenuation. A command remap could test
   it. It is secondary for the dash goal.

## Method (agreed): teacher = m38a + a correction, screened before training, distilled with m38a as its own anchor

- **Step 1, screen** (running, `logs/p47_screen.log`). Six wrapped teachers, as closed-loop policies, on run_limits
  delay / payload / stops / random robots / soft ground / uneven ground, paired with m38a:
  - wheel offset +2 / +3 / +4 / +6 rad/s;
  - F6 residual 15 % / 25 % (`eval_critic/blend_wrap.py`: thigh / calf only, fading in at commands 5.5-6.5, hips and
    wheels stay m38a).
- **Teacher pass criteria:**
  - a measurable gain in its target cells;
  - no speed loss elsewhere;
  - m38a's robustness numbers or better: no new falls or contacts in the delay sweep, sag, soft ground, random robots
    (loaded and unloaded) and uneven ground;
  - no rise in crouch or rear-knee overspeed.

  The two best go through the full battery (gate, grass, multi-seed, slopes, sim2real) before any training. A
  combination (wheel offset + F6 residual) is qualified separately.
- **Step 2, distill** (only teachers that pass):
  - W33 task (m22's ObjD2 chain + `wheel_plant` at 33-35 with the 15 % hedge); warm start from @7595, which is also the
    copy anchor (λ 1000).
  - Teacher labels via `XT_D2_P_JIT` on the rows where the teacher's gate is active (straight, command ≥ 5). The
    teacher is a function of the deployed observations only, so loaded and rough rows can take its labels too, once
    the screen shows the wrapped policy is robust there. Every other row stays held to m38a.
  - The W33 broad copy cut and jitter cut stay at 1.
  - Teacher labels ramp in over 30 updates.
  - Every teacher output keeps m38a's knee-fold floor (calf ≥ −2.2 front / −2.0 rear, Codex).
  - LR 1e-5, at most 200 updates, screens every 25.
- **Arms** (up to 4 GPUs, after the screen):
  1. best wheel-offset teacher;
  2. F6 residual teacher;
  3. the combination, if it qualifies;
  4. a control: m38a in W33 with no teacher (measures task drift).

## λ arms (added 6 Dec on the owner's request; agreed with Codex)

λ (`XT_Y_BC`) sets how much PPO can move the policy compared with copying (loss = PPO + λ · Σ w·mse / #rows with
w > 0). At λ = 1000 the student is close to "m38a + the screened correction". A lower λ lets PPO carry the change
beyond the teacher's gate, at the risk of drifting on m38a's strong cells.

- **Paired λ = 300 arm.** It uses the same qualified teacher as the λ = 1000 arm and keeps everything else equal:
  - the start and the copy anchor (m38a @7595);
  - the training seed, the 30-update ramp, LR 1e-5 and the update budget;
  - **teacher weight 1** (the teacher-to-copy balance is kept, so the arm measures the PPO share of the whole copy
    objective; raising the teacher weight would test copy release instead).

  It takes arm 3's GPU if the combined teacher fails its full battery, or a free GPU.
- **Optional stage 2.** It runs only if the λ = 1000 arm passes with speed headroom left:
  - start from that arm's best passing checkpoint and run up to 100 updates at λ = 300;
  - same teacher, at its full (already ramped) weight;
  - **the copy anchor stays m38a @7595.** Re-anchoring to the stage-1 checkpoint would lock in its off-gate drift
    (Codex; adopted over Claude's re-anchor proposal);
  - promote it only if it passes the original gates and improves the worst-cell speed gain. Otherwise keep the stage-1
    checkpoint.
- **Nothing below λ = 300** in this round. λ = 100 is a tenfold release of the anchor, the regime where plans 41-44
  drifted without gaining speed. F6 trained at λ 100 × teacher weight 3, the same nominal teacher coefficient as
  300 × 1, but from a different base, chain and anchor.
- **Screens for the λ = 300 runs:**
  - an extra paired screen at update 10-15 (loaded launch, 20 ms delay, reverse stops first);
  - then every 25 updates as for the other arms;
  - full battery and fresh-seed confirmation before promotion.
- **Logging:** log the teacher-row fraction and the teacher and copy mse separately.
- **Launch check (all plan 47 arms):** the W33 env file defaults `XT_W33_BCW` and `XT_B4_JIT_BCW` to 0.1. Plan 47 sets
  the broad and jitter copy cuts to 1, so each arm block must export both as 1.0 and its own `XT_Y_BC`. Print the
  resolved values in the training log and check them before the first screen.

## Gates (Codex's numbers, adopted)

**Speed**, against paired m38a at each of 0 / 15 / 20 ms, unloaded and 10 kg:
- held speed +0.10 m/s or better;
- 100 m −0.25 s or better;
- loaded launch loss at 0 ms −0.75 s or better;
- no regression on any D / N plant or on the firm / turf grass cells.

**Robustness**, m38a's exact numbers:

| Cell | Cap |
|---|---|
| delay sweep | 0 falls / 3 contacts |
| sensor delay | 0 / 4 |
| sag | 0 / 0 |
| soft ground | 0 / 1 |
| random robots, unloaded | 0 / 4 |
| random robots, loaded | 3 / 5 |
| grass contacts | ≤ 1 / 96 |
| multi-seed obstacles | ≥ 23 / 36, 0 falls |
| gate categories | at or above m38a's (payload 10 / 17, ≤ 7 falls) |
| reverse-stop, uneven-command-5 and 15 cm step falls | ≤ 4 each |
| mid rms | ≤ 0.28 / 0.24 / 0.22 |
| knee-driver cells (`drv@0` / `drv@20`, added 6 Dec from plan 48): clamped targets, kp ×0.3 within 0.05, kp ×0.5 within 0.1 | no falls or contacts beyond m38a's, mean t100 no worse than m38a's |

**Selection:**
1. Rank passers by their worst improvement across the six target cells.
2. Recheck on 6 seeds, confirm the winner on 8 fresh seeds.
3. **Keep @7595 if none passes.**

## Where the plans differed

| Item | Codex | Decision |
|---|---|---|
| Residual network over a frozen m38a actor | proposed | **No:** it changes the deployed architecture (contract and JIT risk). Standard distillation with m38a as anchor, all non-teacher rows held, gives the same "unchanged outside the gate" intent. |
| Separate loaded-launch mask | proposed | Not needed if the screened teacher is robust on loaded rows, since the teacher is observation-only. Otherwise restrict teacher rows to unloaded with the flat mask. |
| Lag-gated donor labels (d1a style) | only after a label-compatibility check | Deferred. The observation-keyed teachers apply at every delay. |
| Mid-band command remap | screen it | Deferred: secondary for the dash goal; the command shift at ≥ 5 had no effect. |
| Stage-2 copy anchor (λ arms) | keep m38a | **Codex's**: re-anchoring to the stage-1 checkpoint would compound drift. |

## Not doing

- Raw F6 labels; global copy release; reward-only speed tuning; peak-speed targets.
- kp / kd work; long-grass training; field-specific terrain.

## Teacher batteries and launch (6 Dec, 08:27)

Full batteries, paired with m38a (D33 + N35, 2 seeds):

| | m38a | wv2 | wv2 + F6 residual 15 % |
|---|---|---|---|
| 100 m at 0 / 15 / 20 ms | 18.50 / 18.79 / 19.19 | 18.22 / 18.62 / 19.01 | 17.94 / 18.32 / 18.69 |
| payload 2.5-12.5 kg at 0 / 20 ms | 22.33 / 22.07 | 20.63 / 20.91 | 20.41 / 20.53 |
| random robots unloaded falls / contacts | 0 / 4 | 0 / 8 | 0 / 10 |
| random robots loaded falls / contacts | 3 / 5 | 1 / 8 | 2 / 6 |
| multi-seed obstacles | 23 / 36 | 21 / 36 | 18 / 36 |
| gate obstacles | 17 / 18 | 13 / 18 (1 fall, 4 self) | 15 / 18 (3 self) |
| grass contacts | 1 / 96 | 0 / 96 | 5 / 96 |
| soft ground contacts | 1 | 2 | 3 |
| mid rms 0 / 20 ms | 0.272 / 0.221 | 0.342 / 0.299 | 0.342 / 0.299 |

- **Neither teacher passes the strict teacher criteria** as a closed-loop wrapper. Both are faster everywhere
  (combination −0.5 s unloaded, −1.5 to −1.9 s with payload), with no new falls on the delay, sag, soft-ground and
  payload axes. They add contacts on obstacles, random robots and grass, and the mid-band rms rises (the wrapper is
  active on every row above command 5, including turns).
- **Mitigation in the students:** teacher labels only on straight rows (|yaw| < 0.1), command > 5, on the flat tile,
  loaded or not (`XT_W33_FLAT_LOADED=1`, new). Obstacle, rough, turning and mid-band rows stay held to m38a at full
  weight. The gates at m38a's exact numbers decide; keep @7595 if no student passes.
- **Arms** (W33, full resume of @7595, 200 updates, seed 42, GPUs 0-3, `scripts/rl_ownfast/w33.env`):
  - p47a: wv2, λ 1000;
  - p47b: wv2, λ 300;
  - p47c: wv2 + F6 15 %, λ 1000;
  - p47d: control, λ 1000.
- Smoke check: the teacher equals m38a below the gate (max |diff| 0.001); the resolved settings are printed at launch
  (copy cuts 1.0, λ as above).
- Screens (`scripts/rl_ownfast/p47_screen.sh`): 7625 (p47b only, the earliest save; Codex's update 10-15 screen is not
  possible with save interval 25), 7650 / 7700 / 7750, then the full battery on each arm's final checkpoint.

# Change log: branch `shravan-split-arch`

One entry per commit, headed by `<hash> <subject>` (the hash is added in the
next update, since it is only known after committing),
newest first: what changed, why, and what to check if
something breaks. The branch starts from `deva-split-arch` at `2fddbd5`.

## Phase 1 schedules: payload and pushes from 600, heading ramp 600–1200, action_rate from 1200; Phase 2 from 0

**What:** `config/dhav1w/phase1_env_cfg_split_vpies.py` (iterations, 24 env
steps each):

| Schedule | Before | Now |
|---|---|---|
| payload | none to 200, half → full 200–700 | none to **600**, half → full **600–1100** |
| pushes | 0 → full 300–800 | 0 → full **600–1100** |
| `heading_hold` −0.5 → −2 | 800–2800 | **600–1200** |
| `action_rate` −0.01 → −0.08 | 800–2800 | **1200–2800** |
| wheel lock 14 → 3 N·m | 800–2800 | unchanged |
| `wheel_contact_slip` −0.5 → −2 | 800–2800 | unchanged (revisit with the touchdown term) |

The shared `_PENALTY_RAMP_ITERS` is split into one window per reward ramp.

**Why:**
- Payload and pushes waited only for iteration 200 / 300, while the trot is
  still forming (target `trot_gait` > 0.3 by ~300). Now they start when the
  leg std floor's hold ends (600) and are full before the lock softens much.
- `action_rate` mostly prices action noise (∝ std²: about −0.65/s at std
  0.6 and −0.08). The policy can't lower that noise while the floor holds the
  std, so the ramp starts once the floor is gone (1200).
- `heading_hold` at full weight puts a weaving first gait at its 0.5 rad
  clip, which standing still avoids; it needs a trot, not the lock, so it
  ramps over the floor release. Evidence is thin: the only run with it heavy
  from the start (`2026-11-21_19-13-19`) also had slip −4.

**Phase 2** (`phase2_env_cfg_split_vpies.py`) would inherit the 600 hold,
which a warm-started walking policy doesn't need, so it sets its own: payload
half → full over **0–500**, pushes 0 → full over **0–500** (before this
change: payload from 200, pushes 300–800). Its heading / action_rate / slip
are fixed weights, unaffected.

**Checked (CPU):** built Phase 1 and Phase 2 env cfgs and printed every
schedule (P1 payload hold 600 + 500, pushes 600–1100; P2 payload hold 0 +
500, pushes 0–500); play builds have no curricula.

**Watch:** `Curriculum/*_ramp/*`, `Curriculum/payload/envelope`; whether the
trot forms by ~300 and holds through 600–1100 when payload and pushes arrive.

## `5de9024` Log forward tracking below the cap, per column (no gate)

**What:**
- `mdp/commands.py`: a third accumulator band, **mid**, for x, y and yaw:
  |cmd| ≥ `low_band_ceil` (0.5) and below the high band's threshold
  (`min(max(0.75·cap, 0.5), 0.9·cap)`); same exclusions as the other bands
  (probe / sprint / over-cap envs, the first `band_settle_s` after a resample).
  Logged as `Metrics/twist/mid_*`.
- `mdp/curriculums.py` (`column_speed_and_terrain_levels`): per column, over
  the same window as the cap test, logs `Curriculum/speed_terrain_levels/
  mid_rel_err/<column>` and `lo_rel_err/<column>` (low band 0.15–0.5 m/s),
  each Σ|cmd−v| / Σ|cmd| of the forward axis. **No effect on caps or rows.**
  State in `env._xt_speed_col_below_*` (checkpointed; older checkpoints
  without it still resume).

**Why:** handoff §4.4/§5.5. The cap test only scores the top ~25 % of the
cap. In `2026-11-22_00-43-26` the fleet-wide low band was 23–30 % off for
the whole run, and the middle range (0.5 m/s up to the band) was never
measured. Log first, pick a gate bar from real values later.

**Checked (CPU, fake env):** hand-made per-column sums give the expected
mid / lo rel_err (NaN for a column with no slow commands); resuming without
the new state works; task registry imports.

**Watch:** `mid_rel_err/*` vs `rel_err/*` per column, and `lo_rel_err/*`.

## `8954dc8` Bigger obstacle fields: blocks to +-21 m, hurdles to +-26 m

**What:** `config/dhav1w/base_env_cfg_split_vpies.py` (so Phase 1 and Phase 2):
- blocks: placement half-side 9 → 21 m, `count_range` (60, 140) → (342, 798)
  (same density, scaled by area), `max_tries` 8000 → 45600;
- hurdles: outermost ring 12 → 26 m (rings every 1.8–2.4 m, as before).
- Episode length and tile size unchanged (10 s, 100 m tiles).

**Why:** at the obstacle caps (2.0 / 2.5 m/s) the robot left the ±9 / ±12 m
fields after ~5 s of a 10 s episode, so about half of every obstacle episode
was on flat ground, and row promotion (≥ 90 % of commanded distance) was
judged mostly on that flat part. The new half-sides are cap × 10 s (+1 m for
blocks).

**Cost:** terrain boxes ~2.4k → ~12.2k (blocks 1,991 → 11,355; hurdles
352 → 876, counted on CPU from the real generators). Every terrain box is
checked in every env each physics step, so step time may rise; not measured
yet. Block generation 0.2 s → 2.6 s for 20 tiles.

**Temporary:** first timing run on GPU. If too slow, fall back to blocks
±15 m (~5.7k boxes) or a lower outer density; hurdles stay at ±26 m.

**Watch:** collection time per iteration vs `4bad61c`; contact overflow
warnings; `Curriculum/` caps and rows for blocks and hurdles (promotion
should get slower, since the run is now judged on obstacles).

## `4bad61c` Stage 1 leg std: cap 1.0, floor 0.6 held to 600

**What:** `config/dhav1w/split_vpies_rl_cfg.py`, stage 1 only (Phase 1 task):
- std cap (`std_range` upper) 0.6 → 1.0 (`_SOFTLOCK_STD_CAP`); init std stays 0.6.
- `leg_std_floor` (0.45, 1000, 1500) → (0.6, 600, 1200): legs held at ≥ 0.6
  up to iteration 600, floor falls linearly to 0 at 1200. Wheels excluded.
- Entropy stays 0.002. Phase 2 unchanged: cap 0.5 (the warm start projects
  the donor's std into it), floor off.

**Why:** handoff §4.1. Trot discovery followed early leg std across runs:
`15-46-19` (std ~0.6, frozen by the old clamp bug) hit `trot_gait` ≥ 0.5 by
~200 iterations; runs at 0.32–0.45 took ~1000–1100. Holding to 600 gives 2–3×
margin, and the release ends before the wheel lock loosens much (ramp
800 → 2800). With floor = cap = 0.6 the std would be frozen, so the cap is
raised to 1.0 as a safety net (≈ ±0.25 rad on thigh/calf); 4.0 (uncapped)
was rejected since entropy keeps pushing std up early.

**Not isolated:** `15-46-19` also had entropy 0.005, a fixed lock, other
terrains and rewards. This is a guess anchored on that run.

**Checked (CPU):** registered Phase 1 cfg has `std_range` (1e-6, 1.0), init
0.6, floor (0.6, 600, 1200); Phase 2 has (1e-6, 0.5), floor off. Floor
schedule: 0.6 to 600, 0.3 at 900, 0 at 1200. Actors build, JIT == eager.

**Watch in TB:** `Policy/std/dim_*` for the 12 leg dims. Sitting at 1.0 → the
cap binds, raise it. Success: `trot_gait` > 0.3 by ~300. No stable trot by
~500 → hold longer. Std stuck near 0.6 after release with noisy tracking →
hold was too long.

## `5fe6115` Remove the mirror symmetry breakers β and δ

**What:** deleted `mirror_bias` (β, gated output weighting) and
`diagonal_obs_offset` (δ, 0.005 rad on FL/RR thigh+calf `joint_pos`) from the
code entirely, not just set to 0. The mean is again exactly
`a(s) = ½[f(s) + M_a f(M_s s)]`.
- `rl/split_vpies.py`: actor and JIT export lose the β weight, its gate
  (`mirror_bias_gate_speed`, `mirror_bias_window`, `joint_vel_obs_scale`,
  `leg_jv_idx`), δ (`DIAGONAL_OFFSET_COLS`, `obs_offset`, `_actor_input`
  override). Same as pre-β `4147ca7` apart from the wheel soft limit.
- `rl/vpies.py`: `_actor_input` and `_mirror_combine` hooks removed; file is
  identical to `4147ca7`.
- `rl/config.py`: the five `SplitVpiesActorCfg` fields removed.
- `rl/runner.py`: the δ column/scale check and the β gate scale check removed.
- `config/dhav1w/split_vpies_rl_cfg.py`: `_MIRROR_BIAS`, `_DIAGONAL_OBS_OFFSET`
  and their kwargs removed.
- `scripts/set_mirror_bias_dhav1w.py` deleted (β-only tool).
- Docs: `docs/split_vpies_architecture.md` §2.5, Phase 2 docstring.

**Why:** handoff §4.2. The noise-free start-up bow is an eval artefact
(encoder bias ±0.015 makes the first wheel lift at 0.10 s instead of 0.40 s),
and the run with neither β nor δ found the trot fastest. β also hurt yaw.

**Network:** parameter shapes and state-dict keys unchanged (β/δ were
non-persistent), so old checkpoints still strict-load. The forward pass
differs from δ-trained checkpoints (`2026-11-21_*`, `2026-11-22_*`): don't
deploy those with this code; the from-scratch run gives a matching checkpoint.

**Checked (CPU, no env):** Phase 1 and Phase 2 actors build from their RL
cfgs, strict-load `2026-11-22_00-43-26/model_4700.pt`, JIT == eager (max diff
0), mirror equivariance error ~1e-6, Phase 1 wheel outputs exactly 0. Task
registry imports.

**If something breaks:** a stall from a noise-free stand or at a roll → trot
switch; evaluate with `NOISE=1` first. Fallback from the handoff: a
self-extinguishing kick on the exactly symmetric, wheels-still state
(shape-neutral, can be added with a warm start).

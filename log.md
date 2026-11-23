# Change log: branch `shravan-split-arch`

One entry per commit (headed by its subject; find the hash with `git log`),
newest first: what changed, why, and what to check if
something breaks. The branch starts from `deva-split-arch` at `2fddbd5`.

## Remove the mirror symmetry breakers β and δ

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

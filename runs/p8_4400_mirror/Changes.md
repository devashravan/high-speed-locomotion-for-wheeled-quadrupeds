# Changes: p8_4400 → p8_4400_mirror

No training. Only the actor wrapper changes; weights, inputs, actions and `deploy.yaml` are the same as
`runs/p8_4400`.

## What changed

- **Mirror-symmetric actor** (taken unchanged from member A's Phase 3 "soup" policy):
  μ(s) = ½ [ f(s) + M_a f(M_s s) ]. The trot clock mirrors as `[sin, cos] → [−sin, −cos]` (a mirrored
  trot is the same trot half a cycle later).
- New code: `xterra_loco/mjlab/rl/phase10_model.py`
  - `mirror_maps_from_env`: signed index permutations for the `actor`, `gait_phase` and
    `estimator_target` input groups, read from the environment's mirror functions in `rl/symmetry.py`;
  - `MirrorPhaseAdaptiveModel`: Phase 8's `PhaseAdaptiveModel` plus the mirror; loads a Phase 8
    checkpoint as is; without maps installed it equals the Phase 8 actor exactly;
  - TorchScript export with its own gait clock and the mirror (`as_jit`).
- Checks in `scripts/test_phase10.py`: μ(M s) = M_a μ(s) to 1e-4 (the plain actor misses by 5.5),
  export equals the model to 3e-6 over 40 steps.

## Effect (70-run MuJoCo sprint)

| | p8_4400 | p8_4400_mirror |
|---|---|---|
| Fell | 4 | **0** |
| Trunk touched ground | 2 | 3 |
| Stalled (stairs) | 6 | 5 |
| Flat avg / top at 6 m/s | 4.48 / 4.88 | 4.49 / 4.78 |
| Heading change, flat | 42–78° | **0–1°** |
| Heading change, all runs mean / max | 25° / 120° | **13° / 95°** |
| Hardest slope (d1) | 3 / 3 fell | 3 / 3 finished |

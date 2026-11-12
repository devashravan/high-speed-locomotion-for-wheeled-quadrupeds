# p3_soup / 13500 + 14799 + 17000 — 100 m in 18.25 s (5.48 m/s)

A checkpoint soup: the plain mean of the actor and critic weights of three checkpoints of one
training lineage (`scripts/soup_checkpoints.py`). It is one ordinary policy (same network, same
deploy contract), not an ensemble.

| Parent | Task and run | 100 m dash alone |
|---|---|---|
| `model_13500` | `…-Phase3-Course`, run `2026-11-08_11-01-27_p3_s5i_course2` | 19.58 s |
| `model_14799` | same run | 19.46 s |
| `model_17000` | `…-Phase3-Turn`, run `2026-11-08_19-27-54_p3_s5j_turn` (resumed from 14799) | 19.44 s |

| File | What it is |
|---|---|
| `soup_13500_14799_17000.pt` | the averaged checkpoint (optimizer and curriculum state are 13500's) |
| `soup_13500_14799_17000_jit.pt` | TorchScript export (`scripts/export_policy_jit.py`), 360 -> 16, max \|jit - eager\| = 0 |
| `params/` | agent / deploy / env yaml of the Turn run; `deploy.yaml` is identical for both runs |

Rebuild it from the three parents:

    python scripts/soup_checkpoints.py runs/p3_soup/soup_13500_14799_17000.pt \
        <course run>/model_13500.pt <course run>/model_14799.pt <turn run>/model_17000.pt

## Measured (xTerra's evaluator, unmodified; 0 kg unless stated)

| Test | Result |
|---|---|
| 100 m dash, cmd 5, 5 start headings (`sim_gap_sweep.py --configs eval --repeats 5`) | **18.25 ± 0.04 s = 5.48 m/s** (18.20–18.30) |
| same run in detail | 5 m/s reached at 2.7 s, 5.95 m/s over 50–100 m, top 6.07 m/s |
| 100 m dash at cmd 5.5 / 6.0 | 18.26 s / 18.33 s (a command above 5 adds nothing) |
| suite (`test_suite_dhav1w.py`, 22 runs, 0 and 10 kg) | 20/22: flat, turn, 250 N push, uneven 6 / 10 cm, step 10 cm, stairs 8 / 10 cm, drop 10 / 30 cm pass; drop_2m fails (as every model) |
| stairs probes, 8 / 10 cm x cmd 1 / 3 / 5 x 3 headings, 12 s | 2/18 falls, both at cmd 5 on 8 cm (0/3 at cmd 5 on 10 cm) |
| course cmd 1 (`eval_course_dhav1w.py`) | finished, 53.5 m in 56.9 s |
| course cmd 3 / 5 | every obstacle section and the 150 N push passed, falls on the corridor's 90 deg turn |
| corridor alone, 1.5–3.0 m/s | fails (as `model_14799`; only the Turn checkpoints take it, and averaging loses it) |

For comparison, `model_14799` alone: dash 19.46 s (5.14 m/s), suite 20/22, stairs probes 0/18,
course cmd 1 finished.

Details and the other soups: `CHANGES.md`, "Checkpoint soups".

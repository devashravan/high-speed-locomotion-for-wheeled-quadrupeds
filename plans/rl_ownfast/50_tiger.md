# 50: Tiger, m36b @6997 + the corner-payload fix (6 Dec 2026)

**Problem:** on the speed ladder's `corner10` rung (10 kg at +7, +7, +14 cm, three 250 N pushes, deploy_w35), m36b
falls at -1, 0, 3 and 7 m/s. It leans toward the loaded side before any push (about 3 deg standing, 8-10 deg at 3-7 m/s
commands) with the yaw rate wobbling, and a push toward the load rolls it over. m36b's own training had 10 kg corner
cases and 250 N side pushes, but every loaded row was held to the parent by the copy loss (lambda 1000), so PPO never
changed them.

**Run:** the plan 41 / 42 route.
- Full resume of m36b @6997, with copy rows anchored to m36b itself.
- Wheel at the 33-35 endpoint, 15 % hedge.
- LR 1e-5, critic warm-up 10.
- Plan 42 f2's fixes: no broad copy cut above 3 m/s; delays 0 / 10 / 15 / 20 ms; drifting delay on 20 %.
- 500 updates, 4096 envs, saved every 50.
- Task `Phase4-Tiger` (`phase4_tiger_env_cfg.py`).
- Launcher: `bash scripts/rl_ownfast/tiger_train.sh <run> <device>`.

| Change | Setting |
|---|---|
| Side / corner loads | case event on 45 % of resets (was 30 %); corners and sides weighted (about 70 % of cases have a sideways COM offset); 10 / 12.5 / 15 kg |
| Pushes at the loaded side | m22's 250 N lateral push; half of the pushes on side-loaded robots aimed at the loaded side (+-35 deg); loaded robots pushed 1 / 0.6 as often |
| `tg_level` -2 | roll beyond 2 deg (units of 4 deg, squared) + 0.5 roll rate squared, x 0 unloaded -> x 1 at 10 kg, every speed |
| `tg_yaw` -0.5 | yaw-rate error on straight commands, same load weight |
| Copy release | copy weight x 0.1 on side-loaded robots (>= 5 kg, abs(COM y) >= 2 cm) and on loaded robots within 2 s of a push (`XT_TG_BCW`, rl/joint_bc_m22.py); every other row keeps the full m36b copy |

**CPU smoke (64 envs, 3 updates):**
- Full resume loads.
- About 22 % of rows are released.
- Side-loaded robots lean +4.9 to +7.2 deg toward the load (m36b's lean, reproduced).
- With the actor free (`XT_TG_FREEZE=0`), released rows drift about twice as much as the held sprint / stand rows.

**Gates:** ladder `corner10` passes at -1 / 0 / 3 / 7 m/s; Blade Runner >= m36bw35 (143 / 150, C group 21 / 21);
flat 100 m held speed within 0.1 m/s of m36bw35; no new self-contacts.

**Known gap:** the W33 task is m22's. m36b's own later terms (m30 flex, m31 gap floors, m34 front-knee extension, W9
wheel bound, m35 / m36 teacher rows) are not in this repo, as for plans 41 / 42.

**Result (run `2026-12-06_03-53-43_tiger`, 6997 → 7496, 4096 envs, one desktop GPU):**

Checkpoints 7100 to 7496 were screened on the robustness battery with `deploy_w35`. 7496 is best:

| | m36bw35 | Tiger @7496 |
|---|---|---|
| Robustness battery | 143 / 150 | 147 / 150 |
| Pushes | 20 / 23 | 23 / 23 |
| Speed ladder | 40 / 44 | 42 / 44 |
| Flat 100 m | 18.31 s | 18.25 s |
| 25 field grounds | 542.1 s | 538.2 s |

On the ladder's `corner10`, the gate this plan was written for:
- it passes at 3 and 7 m/s;
- it still rolls over at 0 and −1 m/s;
- corner lean is down only 1–2°.

Launch dip, joint stops and heat are unchanged. Tiger @7496 is the submission (`submission/`, `runs/tiger_7496/`).

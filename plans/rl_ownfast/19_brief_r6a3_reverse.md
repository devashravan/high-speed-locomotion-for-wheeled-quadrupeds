# r6a3 reverse stage: compact review request (read-only; answer in <= 150 words; read ONLY the files named here)

Change: `git diff HEAD -- xterra_loco/mjlab/rl/r6_bc.py xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_r6_env_cfg.py scripts/rl_ownfast/r6a_train.sh` and scripts/rl_ownfast/revcal_r6a70.json.
Facts (flat, flipped law, noise): reverse speed for commands -0.25 / -0.5 / -1 / -1.5 / -2 / -2.5 / -3 =
-0.30 / -0.39 / -0.48 / -0.59 / -0.73 / -0.86 / -0.99 m/s, identical at 0 and 20 ms, pure wheel rolling
(rim speed = body speed), no falls, pitch +1 deg. Training command range ends at -1.0.
Plan: base and anchor r6a2 @70 (lateral gate met: 0.5 -> 0.47). Reverse teacher = r6a @70 jit at the command that
gives the requested speed (table above), on flat unloaded settled straight rows commanded -1.05 .. -0.3, row weight 3
(weight 3 worked for lateral: copy went from 55 % to ~90 %). Cohort: 0.8 of the free flat rows, half lateral
(teacher as before, weight 3, to hold it), half reverse (vx -U(0.3, 1.0), D2 kind 1). 90 updates, lr 2e-5.
Gate: -0.5 and -1.0 within 0.15 m/s; lateral, launch, dash, obstacles, pushes, low speed not below r6a2 @70.
Questions: (1) any bug in the diff; (2) is querying the teacher at commands down to -3 (outside its training range)
acceptable given the measurements; (3) D2 kind 1 for the reverse rows: right choice or does a D2 term fight a -1 m/s
target; (4) anything that should stop this run. Say "go" or list blocking changes only.

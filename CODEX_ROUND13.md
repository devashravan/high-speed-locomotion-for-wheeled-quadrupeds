# Round 13 · FastV65 audit and morning qualification

## Findings

- **The Entry59 run is wired correctly.** Its saved `params/env.yaml` and reward table show all three terms. The inherited brake kwargs match `wheel_brake_abs_spin`, including ordered FL/FR/RL/RR sites and joints, `twist_target`, the 3.0–3.5 m/s gate and `max_slip=2`. The default radius is 0.086 m. The import fallback can silently delete the old brake and omit all three terms on another launch. Verify Soup’s reward table too.
- **Two taxes changed across more than the dash lane.** `speed_relaxed` multiplies height cost by `1 - _relax * gate`: above target 3.5 m/s, 0.9 leaves 10% of the unrelaxed cost, one fifth of Track2’s 50%. Torque weight is multiplied by 0.2 at every speed. GRF starts charging above 250 N per wheel and saturates at 400 N. Its lower weight applies to all moving cases. Check loaded launches and rough tracking for regressions.
- **Dash sampling matches the intent.** `commands.py:_dash_lane` draws 50% of flat resets, holds the straight command and uses 5.5–6.5 with `dash_cap_band=0`. Flat terrain has nominal 40% share, so about 20% of starts dash before reset-rate effects. Dashes skip curriculum exams. Reset yaw is randomized and there are zero initial velocities. Training gives no 100 m in-lane guarantee. Compare clean launches and sustained speed by law and command, since aggregate reward also reflects the fresh curricula and MPen’s nonterminal limb contacts.
- **The new terms can still favor backing off.** MOR charges squared clipping excess, and both rim terms charge underspin. They can be satisfied by rolling slower or by spinning ahead of touchdown. The rim terms use projected axle speed as a proxy, with no explicit terrain contact tangent. Compare achieved speed and contacts alongside their losses. Fast’s play config returns before applying these overrides, so qualify the exported training policy with the external evaluators.
- **The automatic post-race check can lose the checkpoint.** `train_and_check.sh` passes a relative JIT path to `quick_speed.sh`, which changes directory. Use absolute paths below. Donor references at command 6.5, held m/s and 100 m seconds: Entry59 linear 5.77/18.6, measured 6.09/17.8. Soup linear 5.79/18.4, measured 6.25/17.4.

## Morning qualification on this laptop

Use Git Bash. Run blocks sequentially after training exits. Set `P` to the absolute exported `model_N_jit.pt` beside the matching raw checkpoint and `params/deploy.yaml`. Use one fresh output directory per checkpoint.

```bash
B='/d/inter iit'
M="$B/high-speed-locomotion-for-wheeled-quadrupeds"
R="$B/rith-run-readonly"
H="$B/hsl-soumil-old"
D="$(dirname "$P")/params/deploy.yaml"
O="$B/own-fast/analysis/round13/$(basename "$(dirname "$P")")_$(basename "${P%.pt}")"
export PATH="$M/.venv/Scripts:$PATH"
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
unset MUJOCO_GL
cd "$R"
export PYTHONPATH="$PWD"
scenario() {
  python scripts/eval_scenario_dhav1w.py -p "$P" --deploy-cfg "$D" \
    --leg-curve "$L" --heading-hold off --seed 0 --no-plot "$@"
}
for L in linear measured; do
  for V in 6.5 7.0 7.5; do
    scenario --cmd-vel "$V" 0 0 --distance 100 --out "$O/flat_${L}_$V"
  done
done
```

Set `C` to the fastest clean common command by linear 100 m time among those meeting the speed and lane gates below on both laws. Use that same cap throughout qualification. If it fails, try the next eligible cap with fresh outputs. Then run:

```bash
for L in linear measured; do
  scenario --cmd-vel "$C" 0 0 --distance 100 --runup 90 \
    --terrain uneven --terrain-height 0.10 --out "$O/mixed_$L"
  scenario --cmd-vel "$C" 0 0 --duration 14 --push-force 250 \
    --push-dur 0.1 --push-times 4 9 --push-side alternate --out "$O/push_$L"
  bash scripts/hw_ladder_dhav1w.sh "$P" --limits "5.5 6.0 $C" \
    --seeds 3 --jobs 3 --leg-curve "$L" --out "$O/ladder_$L"
done
cd "$M"
export PYTHONPATH="$PWD"
python scripts/custom_eval_dhav1w.py -p "$P" --deploy-cfg "$D" \
  --suite full --vmax "$C" --ref-speed 6.5 --jobs 2 --no-plots --out "$O/battery"
cd "$H"
export PYTHONPATH="$PWD"
python scripts/eval_course_dhav1w.py -p "$P" --deploy-cfg "$D" \
  --speeds 1 2 --seed 0 --sections start uneven blocks push corridor finish \
  --uneven-height 0.10 --block-height 0.05 0.10 --push-force 250 \
  --push-dur 0.1 --out "$O/course"
```

**Pass.** Check all 46 entries in `battery/results.json`. Require zero errors or falls, null `trunk_contact_at_s` and `self_collision_frac == 0`. The battery’s printed gate can miss self-contact. Require 24/24 completed ladder runs per rung per law, zero falls/self/body contacts in all qualifying scenario runs, and completed flat/mixed 100 m. For every qualifying 100 m run require `abs(lateral_peak_m) <= 2` m. Flat must sustain forward `vx >= 6.5` for 3 continuous seconds after launch on both laws, using `t` and `vx` from `timeseries.npz`. Built-in `vx_held` covers only 0.5 s. Require both pushes to register and have finite `recover_s`. Check `course_runs.csv` and `course_segments.csv`. Course requires both speeds finished, every section completed, zero off-track fraction and wall contact, and finite `push_recover_s`. The main battery and old course use linear legs. The old course uses operator steering and lacks self-contact telemetry. Use it for lane and settling diagnostics. The 3 s, ±2 m, and course checks are local qualification thresholds. Rank passing candidates by linear flat 100 m time. With zero passers, report no qualified candidate.

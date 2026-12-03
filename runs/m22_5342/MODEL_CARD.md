# m22 @5342 — objective-4 checkpoint (4 Dec 2026)

Files:
- `final.pt` — exported policy (TorchScript), the one to deploy / evaluate (md5 aad4858c0ec6712d0a11cb3d462cc477)
- `deploy.yaml` — deployment config, gains and actuator values unchanged
- `model_5342.pt` — full training checkpoint, for resuming (md5 4c0912273888475a215179fcd046dc8e)

Lineage: m17a @4415 -> m18v @4724 (slope climbing) -> m20b @5033 (objective 2: front-calf smoothing, taught on flat
unloaded straight rows only) -> m22 @5342 (objective 4: drifting actuator delay in training on 35 % of environments,
copy weight x0.1 there). Objective 3 (stance / CoT) made no change.

Measured (evaluator: measured leg curve, flipped braking, sensor noise 1; paired against m20b on the same seeds):
- 100 m dash, 36 seeds: equal at 0 ms (peak ~6.90 m/s, ~16.5 s); 0.026 s faster at 20 ms delay
- nominal dash: 0 / 12 failures; closest same-side wheel distance 189 mm (m20b 172)
- team battery (bars / step / mixed excluded): 257 / 306 (m20b 258)
- smoothness vs m18v: front-calf target jumps ~-20 %, braking smoother; slopes +0.01-0.02 m/s
Known open risk: a delay that jumps up to ~20 ms mid-sprint and stays ~100-200 ms can make the same-side front and rear
wheels touch (scripted-jump replay: 56 / 90 windows; constant or per-step-jittered delay is fine).

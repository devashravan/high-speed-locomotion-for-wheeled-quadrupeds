# m20b @5033 — objective 2, smoother front calves (3 Dec 2026)

Files: `final.pt` (exported policy), `final_weights.pt` (= `model_5033.pt` of the run, for resuming), `agent.yaml`,
`deploy.yaml` (gains and actuator values unchanged).

Lineage: m17a @4415 -> m18v @4724 -> m20b @5033. Change: the teacher is m18v with the front-calf target change limited
to 0.6 rad per policy step; its labels are used only on flat, unloaded, straight rows (`XT_D2_E_FLAT=1`,
`XT_D2_BAND_W=-1`); m18v's own labels everywhere else.

Measured against m18v on the same seeds (evaluator: measured leg curve, flipped braking, sensor noise 1):
- front-calf target jump per step (99th percentile, sprint): -18 %; braking smoother
- 100 m dash, 36 seeds: all clean, speed equal
- team battery (bars / step / mixed excluded): 258 of 306 (m18v 251)
- 10 cm blocks: 39 of 48 (m18v 44 of 48; not a significant difference at this count)
The same teacher with labels on every row (run m20) lost 10 cm blocks and was rejected.

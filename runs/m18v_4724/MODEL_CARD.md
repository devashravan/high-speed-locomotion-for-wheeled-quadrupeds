# m18v @4724 — slope climbing (3 Dec 2026)

Files: `final.pt` (exported policy), `final_weights.pt` (= `model_4724.pt` of the run, for resuming), `agent.yaml`,
`deploy.yaml` (gains and actuator values unchanged).

Lineage: m17a @4415 -> m18v @4724. Change: slope rows pinned at every curriculum level; copy weight x0.1 on climbing
rows so PPO decides there; everything else m17a's recipe.

Measured (evaluator: measured leg curve, flipped braking, sensor noise 1):
- uphill speed without heading hold: 15 deg at command 5 / 7 = 3.04 / 3.07 m/s (m17a 2.30 / 2.25); 11 deg at command 7
  = 3.84 (2.93); 25 deg 1.50-1.67 (1.44-1.53); no stall; clearance >= 55 mm
- flat: equal to m17a within noise (peak 6.905 m/s, 100 m 16.53 s; 20 ms delay 6.37 m/s)
Known limits: heading drift on slopes without a heading hold is larger than m17a's (11-16 deg from a straight start,
46-57 deg from a start turned by 5 deg; m17a 22-24 deg).

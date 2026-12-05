# Timing, not torque, decides DHAV-Hy's 5 m/s trial

xTerra has published no DHAV-Hy datasheet, paper or interface document. Its own GitHub files do describe the closest relative, the wheeled DHAV 1.3 (`dhav1w`), and they match the team's deployment model: a 50 Hz `policy.onnx`, kp 40 / kd 1 on the legs, wheels in velocity mode, a 500 Hz IMU, and PD computed on the motor drivers (documented for SVAN M2), most likely on moteus-style CAN-FD drives controlled from a Raspberry-Pi-5-class BCM2712 (my inference). For m36b @6997 at full stick, which sends the deploy.yaml maximum of 7 m/s, the main risk is timing and gain error, not torque. At command 7, a delay that drifts between 0 and 20 ms fails 13 of 36 dash / push / brake runs (plus 1 of 12 on 4 cm uneven ground), kp ×1.2 fails 8 of 36 (pitch up to 71°), and a 2 % rate of missed ticks cuts the same-side wheel gap from 280 to 209 mm. At command 6.0 the same conditions fail only on uneven ground. Magnetic saturation is an instant loss of torque per amp, not a timed derate, and the team's torque ×0.8 and weak-battery cells already fail 0 times at every command. The torque numbers that can still hurt are a 25 N m `safety.max_torque` clamp in xTerra's own configs and the unresolved real wheel speed (33-35 rad/s in the kit vs 73 rad/s in the repo). Three steps follow. First, run the missed-tick, clamp and gain-threshold cells at 6.0 / 6.5 / 7.0. Second, set `lin_vel_x` max to the highest command that passes, because that is what the joystick and the hidden evaluator will both use. Third, get xTerra's measured latency distribution before any training.

## xTerra's files describe driver-side PD on a Pi-class computer

Every DHAV-Hy figure on the product page is a company claim, which the page itself calls "indicative and confirmed at order". It lists ~23 kg with battery, ~5 m/s wheeled on flat ground, and a 7S4P Li-ion pack: 25.2 V nominal, 29.4 V max, 20 Ah (~504 Wh), with a BMS rated 100 A and **80 A peak charge and discharge**. Locomotion runs on a **Broadcom BCM2712** (4× Cortex-A76 at 2.4 GHz) and navigation on a Jetson with 1024 CUDA cores. Sensors are a "6-axis" IMU with no model named and 14-bit magnetic encoders. The legs use 12 QDD actuators at 40 N m hip/thigh and 80 N m knee with FOC, and the wheels are hub drives with no spec given ([DHAV-Hy page](https://xterrarobotics.com/dhav-hy/)). The page never says "Raspberry Pi". The BCM2712 spec matches a Pi 5 / CM5, which fits the engineer's "~6 ms on a Raspberry Pi" (inference). The DHAV-Hy actuator text is almost word for word the legged DHAV page's, so 40/80 N m is the shared leg spec, not a DHAV-Hy measurement (inference; [DHAV page](https://xterrarobotics.com/dhav/)). No SVAN, DHAV or actuator hardware paper exists. The group's hardware papers use a Unitree Go2 at ±0.5 m/s, so nothing they have published covers the 5 m/s regime ([arXiv 2412.09816](https://arxiv.org/html/2412.09816v1)).

xTerra documents the control path only for SVAN M2. There, **the onboard motor driver applies τ = τ_ff + kp(q_ref − q) + kd(dq_ref − dq)**, the driver is refreshed from a communication node at **1.5 kHz**, the host must stream at **≥ 200 Hz**, and a **~15 ms watchdog holds the last command (zero-order hold)**. Sensors stream at ~500 Hz ([m2_sdk README](https://github.com/xterra-robotics/m2_sdk/blob/main/README.md); [docs Control Interfaces](https://docs.xterrarobotics.com/api/robot-control/)). The wheeled DHAV config uses the same shape:

- `rl: model_filepath: "policy.onnx", inference_rate: 50`
- legs kp 40 / kd 1.0; wheel kp 0 ("velocity-mode") / kd 0.5
- `imu_rate: 500`
- motor map of 4 controllers × 4 channels (hip, thigh, calf, wheel per leg)
- motor temperature warn / fault 65 / 75
- `max_faulted_motors: 2`

([dhav1w.yaml](https://github.com/xterra-robotics/xterra_robots/blob/main/models/dhav1w_description/config/dhav1w.yaml)).

xTerra keeps a moteus fork two commits ahead of upstream. The additions are **"PACE" parameters (inertia, damping, Coulomb friction, deadband) stored in driver flash** ([commit c54768ef](https://github.com/xterra-robotics/moteus/commit/c54768ef.diff)). Upstream moteus r4.11 lists 5 Mbps CAN-FD and a 15-30 kHz control rate ([mjbots/moteus](https://github.com/mjbots/moteus)), the same rate as xTerra's A2 actuator datasheet ([A2 brochure](https://xterrarobotics.com/actuator/Actuator_A2_Brochure.pdf)). Together with the 4×4 motor map, this points to moteus-style drives on one CAN-FD bus per leg (inference; no file names the DHAV-Hy bus). On mjbots' Pi stack, a full command plus query of 12 servos and the IMU took ~740 µs on a Pi 3B+ ([mjbots blog](https://blog.mjbots.com/2020/06/26/measuring-the-pi3hat-r4-2-performance/)). If DHAV-Hy is similar, the bus is far from the bottleneck in a 20 ms tick (inference).

Two caveats limit how much weight these files can carry. `NOTES.md` was written by a coding assistant for an "operator", so "operator confirms" values are relayed statements, not shown measurements ([NOTES.md](https://github.com/xterra-robotics/xterra_robots/blob/main/models/dhav1w_description/NOTES.md)). The m2_sdk README also keeps a separate "Legacy V1 (dhav platform)" API, so DHAV-Hy may not use SVAN M2's interface at all.

### Three xTerra files give three sets of limits

The files disagree with each other and with the team's kit. The older numbers are labelled by xTerra itself as **"a commercially available robot's published figures, not DHAV's"** (NOTES section K).

| Quantity | Product page | dhav1w main (DHAV 1.3, CAD Aug 2026) | dhav1w v0 / feat branch | Team kit |
|---|---|---|---|---|
| Leg torque hip-thigh / knee | 40 / 80 N m | ctrlrange ±40 / ±80; previous robot 34 / 68 on the "same motor, only the reduction changed" (×1.176 torque, ×0.85 speed) | effort_max 23.7 / 45.4 | 38.7 / 77.4 N m plateau |
| Leg speed | none | 17.85 rad/s, "every velocity figure ... is a placeholder" | 21 rad/s | 24.3 rad/s no-load (knee /2) |
| Wheel | hub drive, no spec | 14 N m; **73 rad/s at r 0.077 m (5.61 m/s)**, operator-stated | 14 N m, 60 rad/s | 14 N m stall, 45 no-load, **33-35 rad/s actual** (organiser, 4 Dec) |
| Mass | ~23 kg (press ~22) | 21.27 kg | 13.5 (YAML) / 19.45 (MJCF) | 22.9 kg |
| Software torque clamp | none | `safety.max_torque: 25.0` N m, "would bite during normal operation" | 25.0 | none |

Sources: [DHAV-Hy page](https://xterrarobotics.com/dhav-hy/), [NOTES.md](https://github.com/xterra-robotics/xterra_robots/blob/main/models/dhav1w_description/NOTES.md), [dhav1w.yaml main](https://github.com/xterra-robotics/xterra_robots/blob/main/models/dhav1w_description/config/dhav1w.yaml), [dhav1w.yaml feat branch](https://raw.githubusercontent.com/xterra-robotics/xterra_robots/feat/dhav1w/models/dhav1w_description/config/dhav1w.yaml).

**Inference:** the v0 values 23.7 / 45.4 N m match the MuJoCo Menagerie Go2 ctrlrange of ±23.7 / ±45.43 ([go2.xml](https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/unitree_go2/go2.xml)). The "commercially available robot" is therefore almost certainly the Go2, and those values say nothing about DHAV-Hy.

Three items in this table matter for m36b:

- **Leg torque is consistent.** The kit's 38.7 N m plateau is 97 % of 40 N m.
- **Wheel speed is not.** 33-35 rad/s on r 0.086 m gives 2.8-3.0 m/s of pure rolling, so 5 m/s needs leg stride. The repo's 73 rad/s on r 0.077 m would make 5 m/s mostly rolling. The kit value is the newer, organiser-stated one, but it conflicts with the company's 5 m/s claim (inference).
- **The 25 N m clamp sits in both the DHAV1 and dhav1w configs.** If DHAV-Hy's hardware interface enforces it per joint, it cuts a thigh to about 65 % of its plateau and a knee to about 32 % (inference, arithmetic on the numbers above). The policy holds those joints at ≥ 95 % of the plateau for 20-37 % of the dash. The file's own note says the clamp would bite, which suggests xTerra does not run it as written, but nothing confirms that.

xTerra's simulation conventions are public too:

- **dhav1w.xml:** 0.5 ms RK4 physics; wheel cylinders with condim 6 and friction 0.8 / 0.02 / 0.01. Joint damping 0.1 and frictionloss 0.2 are "hand-picked stabilisation values rather than identified parameters" ([dhav1w.xml](https://github.com/xterra-robotics/xterra_robots/blob/main/models/dhav1w_description/mujoco/dhav1w.xml); NOTES J).
- **xterra_mjlab SVAN M2 recipe:** random action delay of 0-2 steps, **PD gains ×0.8-1.2**, friction 0.3-1.5 and base mass −1 to +3 kg. Its model card says it is "Not hardware-validated" ([constants.py](https://github.com/xterra-robotics/xterra_mjlab/blob/master/xterra_mjlab/assets/svanm2/constants.py); [env_cfgs.py](https://github.com/xterra-robotics/xterra_mjlab/blob/master/xterra_mjlab/tasks/velocity/config/svanm2/env_cfgs.py); [MODEL_CARD.md](https://github.com/xterra-robotics/xterra_mjlab/blob/master/MODEL_CARD.md)).

Those ranges show what xTerra treats as normal hardware spread. m36b fails at command 7 under one of them (kp ×1.2).

## At full stick, m36b is clean nominally but fragile to drifting delay and higher gains

deploy.yaml for m36b @6997 declares `lin_vel_x [-1.0, 7.0]`, `lin_vel_y [-0.5, 0.5]` and `ang_vel_z [-1.0, 1.0]`, so **full forward stick is command 7.0** ([team analysis](../research_notes/DHAV%20Hy%20hardware%20and%20sim2real/team_analysis_call_points.md)). At command 7 the operating-point map is clean in nominal conditions (12 seeds × W 33-35):

- middle-50 m mean 6.16-6.29 m/s at 0 ms delay and 5.55-5.66 m/s at 20 ms
- 0 failures
- same-side wheel gap ≥ 288 / 257 mm

The robustness sweep (12 seeds per cell, W 34, measured leg curve, mirrored braking) shows where it breaks. A cell's entry counts failures by test (dash, 250 N push, braking, 100 m on 4 cm uneven ground); "un4" is the uneven run.

| Condition | 5.75 | 6.0 | 6.5 | 7.0 |
|---|---|---|---|---|
| nominal | 0 | 0 | 0 | 0 |
| fixed 20 ms | un4 3 | 0 | un4 6 | un4 4 |
| jitter 0-20 ms | un4 2 | un4 1 | un4 1 | un4 1 |
| drift, τ 100 ms | un4 2 | un4 2 | dash 1, push 1 | **dash 6, push 4, brake 3, un4 1** |
| drift, τ 500 ms | un4 1 | un4 2 | dash 2, push 1, un4 1 | dash 2, push 4, brake 1, un4 2 |
| stale sensors 20 ms | 0 | un4 4 | un4 2 | un4 6 |
| kp ×1.2 | 0 | 0 | 0 (pitch 24°) | **dash 2, push 3, brake 3 (pitch 71°)** |
| fixed 30 ms | un4 9 | un4 8 | dash 7, push 4, brake 3, un4 5 | dash 5, push 7, brake 4, un4 8 |
| middle-50 m mean, nominal / worst realistic | 5.38 / 4.94 (kp 0.8) | 5.65 / 5.08 (kp 0.8) | 6.17 / 5.15 (weak battery) | 6.23 / 5.15 (weak battery) |

Fixed 40 ms breaks every command. Zero failures at every command came from:

- noise ×2 and encoder bias 0.03
- torque ×0.8 / ×0.9 and battery sag ×0.9 / ×0.85
- the weak battery (torque ×0.8 + sag ×0.85)
- kp ×0.8 and kd ×0.8 / ×1.2
- friction 0.4 / 1.0 and +15 % mass

([team sweep](../research_notes/DHAV%20Hy%20hardware%20and%20sim2real/team_analysis_call_points.md)).

The pattern is sharp. **From 6.0 to 7.0, failures move from uneven ground only into dash, push and braking**, and they do so under exactly two kinds of disturbance: a delay that changes over time, and stiffer-than-nominal PD. Torque loss, voltage sag, friction and mass barely matter. kp ×1.2 is the edge of xTerra's own gain randomisation, so at 7 the policy fails inside the range xTerra itself treats as normal hardware spread (inference).

The missed-tick screen points the same way (laptop, 6 ms base delay, previous target held, 3 seeds, no falls):

| Tick-drop probability | 0 | 0.02 | 0.05 | 0.10 |
|---|---|---|---|---|
| Command 7: worst same-side gap / 100 m time | 280 mm / 17.81 s | **209 mm** / 17.90 s | **153 mm** / 18.18 s | **145 mm** / 18.89 s |
| Command 6: worst same-side gap / 100 m time | 296 mm / 19.33 s | 289 mm / 19.34 s | 264 mm / 19.37 s | 229 mm / 19.58 s |

At command 7, a 2 % drop rate already pushes the gap below the plan's 220 mm every-step gate, which is a proposed engineering estimate ([hw5 plan](../plans/hw5_real_robot_plan.md)). At command 6, a 10 % rate still passes it. Three seeds make this a screen, not a qualification.

The torque study at command 7 explains why timing is the dangerous axis ([team analysis](../research_notes/DHAV%20Hy%20hardware%20and%20sim2real/team_analysis_call_points.md)):

- The rear knee spends 32-35 % of the dash at ≥ 95 % of its limit across 0-20 ms delay.
- The front thigh rises from 20 % to 37 % as delay grows.
- **Most of that limit time is in swing**: rear knee 26 % in swing vs 8 % in stance at 0 ms.

At 5-6 m/s the body moves 0.10-0.12 m per tick, so a missed tick is 12-20 % of a swing (inference, [literature notes](../research_notes/DHAV%20Hy%20hardware%20and%20sim2real/qdd_sim2real_literature.md)). A swing that is already torque-limited cannot catch up after a held target, and a late leg shows up as a shrinking same-side wheel gap (inference). Because the kit wheel caps pure rolling at 2.8-3.0 m/s, the stride has to supply the rest of the 5 m/s+, and that keeps the legs in this high-torque, high-speed region (inference).

Speed margin pulls the other way. Under 20 ms delay (fixed or stale), every command gives 5.24-5.62 m/s. Under the worst realistic factor, 5.75 drops to **4.94**, below 5, and 6.0 holds only **5.08**. Published fast robots lost much of their simulated speed on hardware:

- **Mini Cheetah RL:** 5.46 m/s in sim vs 3.81 ± 0.09 m/s real with online system ID, and 2.49 without ([Rapid Locomotion, Table IV](https://ar5iv.labs.arxiv.org/html/2205.02824)).
- **Wheeled ANYmal:** peaked at 5.0 m/s against a 6.3 m/s hardware limit ([arXiv 2405.01792](https://arxiv.org/html/2405.01792v1)).

No simulated margin of 0.08-0.15 m/s above 5.0 guarantees 5 m/s on the real robot. Speed therefore argues for commanding at least 6.5, while robustness argues for at most 6.5 (inference). That tension is the core decision.

## Answering the three call points

### Point 1: saturation is a loss of torque per amp, with no clock

The literature separates two limits. The continuous torque limit is thermal, and legged robots run above it intermittently. **Saturation is a current-dependent drop in torque constant**: "the torque/current relationship becomes highly nonlinear as the torque constant decreases" ([Wensing et al. 2017, Sec. IV, Fig. 7](http://www.mit.edu/~pwensing/Papers/Wensing_et_al-2017-TRO.pdf)). Measured examples:

- **AK80-9 QDD:** effective Kt fell linearly from **0.147 to 0.125 N m/A at 20 A**, 15 % below linear ([Nesler et al. RA-L 2022, Sec. III-C](https://locolab.robotics.umich.edu/documents/NeslerGregg-RAL2022.pdf)).
- **moteus fit:** about −13 % at 40 A and −27 % at 60 A (inference from the published fit, [mjbots blog](https://blog.mjbots.com/2025/12/04/fitting-moteus-motor-saturation-models/)). moteus models saturation on the drive itself ([mjbots blog 2020](https://blog.mjbots.com/2020/07/31/dealing-with-stator-magnetic-saturation/)), and xTerra runs a moteus fork. Whether their drive turns torque commands into current with a constant Kt or with this model is unknown.

So "≥ 95 % of the curve for 30-35 % of the dash" cannot trip anything through saturation, because saturation has no duty-cycle memory. What it can do is deliver less torque than commanded exactly in the top band (inference, [literature notes](../research_notes/DHAV%20Hy%20hardware%20and%20sim2real/qdd_sim2real_literature.md)). The team's leg curve is an **output-torque** dyno curve, so its 38.7 N m plateau already includes whatever saturation the dyno saw at its current limit (inference). A uniform torque ×0.8 removes more torque than a 10-15 % loss confined to the top band, and that cell failed 0 times at every command. The weak-battery cell (torque ×0.8 plus no-load speed ×0.85) did the same, while also shrinking the high-speed corner, which a falling bus voltage or a hot winding would shrink in reality ([Tao et al. 2026, Sec. III-A](https://arxiv.org/html/2609.13289v1)).

What remains is heat. Near the peak, each extra amp buys less torque and more copper loss, roughly 1.25× a linear-Kt estimate at 95 % of peak (inference from a 15 % Kt loss). On the Go2, thermal time constants are "tens of minutes" ([arXiv 2611.22231](https://arxiv.org/html/2611.22231)), so a ~18 s dash barely heats the case, but repeated runs and hot starts do (inference). xTerra's configs fault motors at 75 (warn 65), and its SVAN M2 docs warn that "prolonged high-torque commands can damage the actuator" ([docs API](https://docs.xterrarobotics.com/api/)). The steelman of the team's 35 % rule is therefore that it is a heat budget, not a saturation rule, and xTerra's own wording supports keeping it.

**Reply to xTerra (proposed):** We read your point as: near the peak the limit is the motor's physics (torque per amp falls), not a timed derate. Our leg curve is output torque from a dyno, and we have tested uniform torque ×0.8 / ×0.9 and a weak battery with 0 failures at commands 5.75-7. We keep the time at ≥ 95 % as a heat budget. We then ask the questions on the dyno conditions, drive Kt handling, thermal trip and the 25 N m clamp (questions 2-3 below).

### Point 2: full stick sends 7, so 7 is the operating point unless we declare less

On SVAN M2 the joystick axis is normalised ("−1.0 = max forward"), published at 200 Hz, and a physical joystick overrides network commands ([m2_sdk README](https://github.com/xterra-robotics/m2_sdk/blob/main/README.md)). If DHAV-Hy maps that axis onto deploy.yaml's range, as the engineer said, a sprint trial runs at command 7. That is the command with the brittle drift and kp cells and the worst tick-miss gap loss (inference).

The hidden simulator evaluation uses the same deploy.yaml and, per xTerra's 30 Nov feedback, sweeps the declared range and reports peak per command ([team analysis](../research_notes/DHAV%20Hy%20hardware%20and%20sim2real/team_analysis_call_points.md)). So the declared maximum sets both the leaderboard ceiling and the real-robot operating point. Two consequences follow (inference):

- **Lowering the max costs little in the mean.** The nominal middle-50 m mean at 6.5 is 6.17 vs 6.23 at 7, but the peak cost of declaring 6.5 has not been measured.
- **Tests differ from the trial in other ways.** A thumb ramps the command while the team's tests step it from standing, which makes the tests harsher on launch. The joystick also allows full forward together with full yaw (±1.0) or lateral (±0.5), a combination the sweep does not cover at 7.

**Reply to xTerra (proposed):** Understood: full stick = the deploy.yaml max, and robustness must hold there. We will qualify the declared max itself and lower it if it fails. We then ask whether any ramp exists in their command path and whether full stick could be mapped lower for the first runs (question 6).

### Point 3: a missed tick is a 40 ms hold, and at 7 it costs wheel gap

On the robots that publish it, PD runs on the drivers at 10-40 kHz and the host streams targets. Measured action delays are about one 50 Hz tick:

- **Go1:** ~20 ms, modelled as a constant delay ([Walk These Ways, Sec. 3.3](https://arxiv.org/pdf/2212.03238)).
- **Asimov humanoid:** median ~13 ms. It trained with U[0, 25] ms action delay and kept PD on the drives, because a host-side torque would leave "a stale torque on the motor" when a packet is late ([arXiv 2612.03747](https://arxiv.org/html/2612.03747v1)).
- **xTerra's own group** measures round-trip latency on its Go2 work and replays it in sim as a histogram with 5 ms bins ([arXiv 2503.10401, Sec. V-A](https://arxiv.org/html/2503.10401v1)). They can probably produce the same histogram for DHAV-Hy (inference).

**Inference on the DHAV-Hy loop.** If DHAV-Hy follows SVAN M2 (≥ 200 Hz stream, ~15 ms watchdog), a 50 Hz policy cannot feed the drivers directly. Something must republish the held target between ticks, or the watchdog would trip every tick. A missed policy tick then holds the previous target for 40 ms instead of 20, which is what the team's tick-drop test models. A missed stream is different: it hits the watchdog. That means zero-order hold on SVAN M2, but on DHAV-Hy it could be torque-off, and the dhav1w config's `comm_timeout_ms: 200` suggests a looser timeout.

The ~6 ms inference is 30 % of the 20 ms period. It is harmless as a fixed read→infer→send delay. Overruns from OS jitter, Pi thermal throttling or garbage collection are the danger. Asimov's fixes target exactly those: a PREEMPT_RT kernel, an isolated core, a cooling fan and an SPI-CAN controller instead of USB-CAN ([arXiv 2612.03747](https://arxiv.org/html/2612.03747v1)).

The team's evidence agrees with the engineer, at command 7 specifically:

- Fixed and per-tick jitter of 0-20 ms are survivable at every command (failures on uneven ground only).
- Drifting 0-20 ms delay fails dash, push and brake at 7, and fixed 30 ms fails them at 6.5 and 7.
- A 2 % tick-drop rate costs 71 mm of wheel gap at 7 vs 7 mm at 6.

The realistic case is fixed ~6-10 ms with rare misses at p ≈ 1-5 %. That case has not yet been run at 12 or more seeds; the `XT_TICKMISS_P` evaluator option is planned but not built yet.

**Reply to xTerra (proposed):** Agreed, and our sim shows the same sensitivity at full stick. Please share the measured observation-to-applied-target latency (median, p99), the tick-miss rate, and what the drive does on a missed tick vs a watchdog timeout. We will then test exactly that schedule (question 1).

## Prioritised actions and the questions for xTerra

All of the following is simulation and evaluation unless marked. No training starts before the team lead's go. 0 failures in 36 runs still allows up to ~8 % failure per cell at 95 % confidence ([hw5 plan](../plans/hw5_real_robot_plan.md)), and 12-seed cells allow more.

| # | Action | Gate / decision it feeds |
|---|---|---|
| 1 | Finish the queued 12-seed Mars set (6 ms base delay, tick drop 2 / 5 / 10 %, torque ×0.6 / ×0.7, commands 6 and 7). **Add command 6.5** and per-joint clamp cells at 25 N m (thighs only; knees only). | 0 falls / self-contacts; same-side gap ≥ 220 mm at every physics step (E). Shows whether a live 25 N m clamp or tick misses rule out 7. |
| 2 | Build `XT_TICKMISS_P` in the evaluator copy: fixed 6-10 ms + p 1-5 % misses, also combined with drift τ 100 ms, with misses timed in swing vs stance. Run 36 fresh seeds on the limiting cells at 6.0 / 6.5 / 7.0. | The realistic version of the engineer's "one tick miss". |
| 3 | Refine the kp threshold at 6.5 and 7: kp ×1.05 / ×1.1, crossed with kd ×0.8 / ×1.2. | Margin against xTerra's own ±20 % gain spread and a possible gear-ratio scaling error (question 4). |
| 4 | Price the max: official evaluator peak and 100 m time at declared max 6.5 vs 7.0, same seeds. | The deploy.yaml decision below. |
| 5 | Joystick realism at the chosen max: thumb-like ramp vs step launch; full forward + yaw ±1.0 and + lateral ±0.5; release to 0; reverse to −1. | Covers what an operator will actually do. |
| 6 | Hardware physics in the evaluator copy (hw5 step 3), only if 1-3 leave margin: saturation τ_sat = τ_pd(1 − a\|τ_pd\|/τ_peak), a ∈ [0, 0.2], scaled so the plateau stays 38.7; complementary-filter IMU with ±2° mount; bus sag tied to total power. Log total electrical power and braking regeneration at 7 against the 80 A BMS (~2.0 kW at 25.2 V, inference). | Separates saturation from uniform torque loss; checks for a BMS trip the sim cannot show. |
| 7 | Training, only if 1-3 fail at every candidate max ≥ 6.5: fine-tune m36b with base latency U[0, 25] ms + per-tick miss p ~ U[0, 0.05] + kp/kd ×0.8-1.2 at commands 6-7, anchored to the parent, against an equal-budget continuation (hw5 step 4c). Do not repeat drift-only training, which failed on m22b / m23 / m23b. | Needs the lead's go. |

**deploy.yaml.** Leave kp / kd and every actuator value as supplied. Choose `lin_vel_x` max from the results:

- **7.0** if actions 1-3 pass at 7 with 36 seeds.
- Otherwise **6.5**, if it passes and action 4 shows a small peak cost.
- Otherwise **6.0**, the cleanest command, whose worst realistic mean is still 5.08.

Keep `lin_vel_y` / `ang_vel_z` unless action 5 fails. Separately, check the wheel kd the team deploys against the 0.5 in xTerra's dhav1w config. At kd 0.5, a 10 rad/s wheel-speed error gives only 5 N m (inference, [hardware notes](../research_notes/DHAV%20Hy%20hardware%20and%20sim2real/xterra_hardware.md)).

**Questions for xTerra**, in priority order:

| # | Question |
|---|---|
| 1 | On DHAV-Hy, what is the measured observation-to-applied-target latency (median, p99) and how often is a policy tick missed? Does the Pi send targets at 50 Hz, or does a loop republish held targets at ≥ 200 Hz? On a missed tick or watchdog timeout, does the drive hold the last target or cut torque, and after how many ms? Could you share a latency histogram like the 5 ms-bin one in your Go2 papers? |
| 2 | Is `safety.max_torque: 25.0` (present in the dhav1 and dhav1w configs) active on DHAV-Hy, and is it per joint or global? |
| 3 | Was our leg curve (38.7 N m plateau, 24.3 rad/s no-load) measured as output torque at the drive's current limit, and at what bus voltage? Does the drive convert torque to current with a constant Kt or with a saturation model? What is the thermal behaviour at 65 / 75: derate or fault? |
| 4 | Is kp 40 / kd 1 applied in joint space at the output shaft? Was the drive-side conversion updated for the DHAV 1.3 reduction change (×1.176)? Can you share the identified PACE values (inertia, damping, Coulomb friction, deadband)? |
| 5 | Wheel: what are the real maximum speed (33-35 vs 73 rad/s) and radius (0.086 vs 0.077 m), what does the drive do when the ground drives the wheel faster than its target, and what regeneration current does the BMS accept? |
| 6 | Does full stick map exactly to the deploy.yaml max? Is there any ramp or slew limit in the command path, and can full stick be mapped lower for the first runs? |
| 7 | Trial protocol: staged speeds, surface, scored interval, how speed is measured, battery state of charge, payload, start and stop procedure. |
| 8 | Which IMU and attitude filter produce projected gravity, and where is the IMU mounted? |
| 9 | Is the knee a plain 2:1 extra reduction, or belt-coupled to the thigh as on SVAN M2 (motor_calf = gear·(q_calf + 0.5 q_thigh))? |
| 10 | How long can the BMS sustain its 80 A peak, and what happens beyond it? What does `max_faulted_motors: 2` do in practice? |

## Conclusion

The call changes the team's risk ranking. The torque story the team has worried about, the 95 % / 35 % rule, is the best-covered axis: saturation is already in an output-torque dyno curve, and uniform torque cuts break nothing. The open dangers are things no simulation can settle alone: the real latency distribution, whether a 25 N m clamp is live, and which wheel the robot actually has. The sharpest new fact is that at command 7 m36b fails inside xTerra's own training spread (kp ×1.2) and loses its wheel gap at a 2 % tick-miss rate, while at 6.0 both are benign. The joystick and the hidden evaluator mean the declared maximum is the operating point.

The team's choice therefore sits on a narrow ridge. Commands of 6.0 or below give too little speed margin for a sim-to-real speed loss that, on published robots, has ranged from wheeled ANYmal's 79 % of its hardware wheel limit to Mini Cheetah's 3.81 vs 5.46 m/s. Command 7 is not yet robust to the timing faults xTerra's engineer named. Qualifying 6.5 and getting xTerra's latency numbers before any retraining is the cheapest way to settle it.

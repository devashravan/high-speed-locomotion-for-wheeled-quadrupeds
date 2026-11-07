# Wheel-ground contact modelling for RL wheeled-legged robots, and exploration-noise (std / entropy) schedules near convergence

Robot context, for relevance only. The DHAV-1W wheel collision geom in the project MJCF is `type="cylinder" size="0.086 0.027"` (radius 0.086 m, half-length 0.027 m), `priority="1" condim="6" friction="0.8 0.02 0.01"` — source: local file `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\xterra_loco\mjlab\assets\dhav1w\xmls\dhav1w.xml` (geom `FL_wheel_collision`).

## Q1. Which wheeled-legged RL works describe wheel collision geometry, friction randomisation and motor speed/torque limits? Exact ranges.

### Takeaway
Published wheeled-legged RL papers rarely state wheel collision geometry or a wheel-specific friction range. Most randomise one ground/body friction coefficient, typically somewhere in 0.1–2.0, and model the wheel motor as a constant torque and velocity clip (Go2-W in Isaac Lab: 23.5 N·m, 30 rad/s) or a learned actuator net (ANYmal-on-wheels). None of the sources I found gives a torque-speed curve with numbers. The most explicit public wheel-contact randomisation I found is mjlab's condim-6 foot friction for Go1: separate sliding, spin and roll ranges.

### Cited Findings
**ANYmal on wheels (Lee, Bjelonic, Reske, Wellhausen, Miki, Hutter; Science Robotics 9(89), 2024)**
- The low-level action is 16-D: 12 joint position commands plus 4 wheel velocity commands, sent to each actuator's PD controller. No action scale is given in the main text. — [arXiv HTML 2405.01792](https://arxiv.org/html/2405.01792)
- Wheel actuators are "pseudo-direct drives" without accurate torque measurement. They are modelled with a learned network that maps the velocity target and velocity history to motor current, I_t = f(φ̇_target | past velocities), and torque is τ = K_τ·GR·I + τ_friction (values of K_τ and GR not given). Joint-friction constants C1 and C2 are randomised, but no ranges are given in the main text. — [arXiv HTML 2405.01792](https://arxiv.org/html/2405.01792)
- The speed limit comes from "maximum joint speed of 45 rad/s multiplied by the wheel radius of 0.14 m" (6.3 m/s hardware limit; the Discussion says 6.2 m/s). Peak measured flat-ground speed was 5.0 m/s, and the average during autonomous missions was 1.68 m/s. — [arXiv HTML 2405.01792](https://arxiv.org/html/2405.01792)
- Wheel collision shape, wheel friction model and the friction-randomisation range are not specified in the main text. A fixed friction of 0.7 is used for the simulated slope tests. The simulator is described only as a "custom-built simulation environment". Details are deferred to the Supplementary Materials, which I could not access. — [arXiv HTML 2405.01792](https://arxiv.org/html/2405.01792)

**Unitree Go2-W, Isaac Lab "robot_lab" (the de facto open config used by several Go2-W papers)**
- Wheel actuator: `ImplicitActuatorCfg` with `joint_effort_limit=23.5`, `joint_velocity_limit=30.0`, `stiffness=0.0`, `damping=0.5`, `friction=0.0`. The legs use the same effort and velocity limits with stiffness 25, damping 0.5. These are flat limits, with no torque-speed curve. — [robot_lab assets/unitree.py](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/assets/unitree.py)
- Wheel action: `JointVelocityActionCfg`, `scale=5.0`, `clip=(-100, 100)`. Leg position action scale is 0.125 for hips and 0.25 for other joints. Wheel joint positions are removed from observations (`joint_pos_rel_without_wheel`). — [robot_lab Go2-W rough_env_cfg.py](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/unitree_go2w/rough_env_cfg.py)
- Friction DR (base velocity env, one material for all bodies, wheels not singled out): `static_friction_range=(0.3, 1.0)`, `dynamic_friction_range=(0.3, 0.8)`, `restitution_range=(0.0, 0.5)`, `num_buckets=64`. — [robot_lab velocity_env_cfg.py](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)
- "Racing a Wheeled Quadruped" (Go2-W, Isaac Lab + robot_lab, 4096 envs), Table 3: static friction U(0.3, 1.0), dynamic friction U(0.3, 0.8), base mass offset U(−1.0, 3.0) kg, other-body mass scale U(0.7, 1.3), CoM offset ±0.05 m per axis, actuator stiffness and damping scale U(0.5, 2.0). Commanded v_max is 3.0 m/s and peak measured speed 2.23 m/s. Their MPC layer uses a linear tire model with C_αf = 800 N/rad and C_αr = 750 N/rad, and assumes all wheels stay in contact. Wheel torque limits are said to be enforced, but no values are given. — [arXiv HTML 2606.26313](https://arxiv.org/html/2606.26313)

**Wheel-Legged-Gym (wheeled biped, Isaac Gym / legged_gym fork)**
- `friction_range = [0.1, 2.0]`, `restitution_range = [0.0, 1.0]`, `init_noise_std = 0.5`, `entropy_coef = 0.01`. — [Wheel-Legged-Gym base legged_robot_config.py](https://github.com/clearlab-sustech/Wheel-Legged-Gym/blob/master/wheel_legged_gym/envs/base/legged_robot_config.py)
- Wheel joint gains: stiffness 0 and damping 0.5 (pure velocity damping). `vel_action_scale = 10.0`, `pos_action_scale = 0.5`. — [Wheel-Legged-Gym wheel_legged_config.py](https://github.com/clearlab-sustech/Wheel-Legged-Gym/blob/master/wheel_legged_gym/envs/wheel_legged/wheel_legged_config.py)

**Other wheeled-legged and wheeled RL works (from search-result snippets, full text not verified)**
- CTBC (wheeled biped climbing), Table III: friction [0.2, 1.6], restitution [0.0, 1.0], payload [−0.5, 2] kg, Kp factor [0.8, 1.2], motor torque [0.8, 1.2], step delay [0, 20] ms. The wide friction and restitution ranges are meant to compensate for simplified contact physics, with restitution standing in for tire passive damping. — [arXiv 2509.02986](https://arxiv.org/pdf/2509.02986) (snippet)
- FLORES (wheel-legged, Isaac Gym): the wheel action is a desired velocity, and joint friction, mass and dynamic properties are randomised. Numbers are in Table II, which I did not see. — [arXiv 2507.22345](https://arxiv.org/html/2507.22345v1) (snippet)
- ATRos (wheeled-legged): randomises masses, CoM, payload, "ground properties", motor strength, PD gains, delay and pushes. No numbers were visible, and the PDF body could not be parsed. — [arXiv 2510.09980](https://arxiv.org/pdf/2510.09980) (snippet)
- Isaac Gym paper example DR table: friction uniform scaling [0.7, 1.3], link mass [0.5, 1.5], joint damping loguniform [0.3, 3.0]. — [Isaac Gym paper](https://www.researchgate.net/publication/354116052_Isaac_Gym_High_Performance_GPU-Based_Physics_Simulation_For_Robot_Learning) (snippet)

**Wheel collision geometry: the one detailed comparison found (humanoid roller-skating, Isaac Lab / PhysX, 2026)**
- STL mesh wheels: PhysX mesh cooking creates proxy geometry where "contact normals can jump", which makes passive rolling unstable.
- A full sphere gives analytic, stable rolling, but with R = 32 mm it is 64 mm wide against a real width of 23.13 mm (about 2.77×). It gives false lateral support beyond about 21.2° of roll.
- The chosen fix is a "sliced cylinder": 9 narrow cylinders along the wheel width. Throughput is about 2.91e4, 1.49e4, 7.13e3 and 3.97e3 steps/s for 1, 3, 9 and 15 slices.
- Wheel-ground friction is randomised, but no ranges are reported. — [arXiv HTML 2607.10815](https://arxiv.org/html/2607.10815)

**legged_gym baseline (the template most wheeled forks inherit)**
- `randomize_friction = True`, `friction_range = [0.5, 1.25]`, `push_robots = True`, `max_push_vel_xy = 1.0`. — [legged_gym legged_robot_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py)

**mjlab (MuJoCo Warp) Go1 velocity task: the most explicit per-axis contact randomisation found**
- The base velocity env randomises foot friction in `ranges=(0.3, 1.2)` with `shared_random=True` (all feet share one value). — [mjlab velocity_env_cfg.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/velocity_env_cfg.py)
- The Go1 config replaces that with "per-axis friction events for condim 6", all at startup:
  - slide (axis 0): abs uniform (0.3, 1.5)
  - spin (axis 1): abs log-uniform (1e-4, 2e-2)
  - roll (axis 2): abs log-uniform (1e-5, 5e-3)
  — [mjlab go1/env_cfgs.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/config/go1/env_cfgs.py)
- Go1 full-collision config: `solref=(0.01, 1)` on all collision geoms; feet get `condim=6`, `priority=1`, `friction=(1, 5e-3, 5e-4)`; all other colliders get condim 1 (frictionless). A second collision config in the same file uses `condim=3`, `priority=1`, `friction=(0.6,)`, `solimp=(0.9, 0.95, 0.023)`. — [mjlab go1_constants.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/asset_zoo/robots/unitree_go1/go1_constants.py)

**Rolling-resistance reference values (vendor and engineering sites, low-quality sources)**
- Hard (95A) polyurethane caster on smooth concrete: Crr ≈ 0.03; soft rubber (70A): 0.06–0.08. — [CasterHQ](https://casterhq.com/blogs/engineering-specifications/rolling-resistance) (vendor, via snippet)
- Pneumatic tyres on smooth asphalt or concrete: 0.007–0.02, most often about 0.012. — [MATEC Web of Conf. 2019](https://www.matec-conferences.org/articles/matecconf/pdf/2019/03/matecconf_mms18_01005.pdf) (snippet)

### Inferences
- (Inference.) The DHAV evaluator's rolling coefficient of 0.01 is outside every published contact-randomisation range I found. It is 2× the top of mjlab's Go1 roll range (5e-3 m) and 20× mjlab's nominal Go1 foot roll value (5e-4 m). Its torsional value of 0.02 sits at the top of mjlab's spin range (2e-2). If you randomise the evaluator's contact, the evaluator's value should be inside the range, not at or beyond its edge.
- (Inference, using the MuJoCo semantics in Q2.) Rolling friction μ_r = 0.01 m on a wheel of r = 0.086 m gives a resistive torque of up to μ_r·N, which equals an equivalent rolling-resistance coefficient Crr ≈ μ_r / r ≈ 0.116. That is roughly 4–15× the Crr of polyurethane caster wheels or pneumatic tyres quoted above. The evaluator therefore applies a large, constant brake on any grounded rolling wheel. That fits the observed 1.1 m/s gap: 5.79 m/s in condim-3 training versus 4.65 m/s under condim 6.
- (Inference.) A wheel rim speed cap of about 3.3 m/s at r = 0.086 m means a wheel speed limit near 38 rad/s. ANYmal-on-wheels reaches 6.3 m/s with 45 rad/s × 0.14 m, so most of its higher wheel-only speed comes from wheel radius, not motor speed.
- (Inference.) No wheeled-legged source here models a torque-speed (back-EMF) curve explicitly. They either clip torque and velocity separately (robot_lab: 23.5 N·m, 30 rad/s) or learn the actuator (Lee et al.). A velocity clip lets full torque reach the rim right up to the speed limit, so in simulation the wheels can brake or drive harder near saturation than a real motor could.

### Gaps
- Lee et al. 2024 Supplementary Materials (PPO hyperparameters, DR ranges, wheel collision shape) were not accessible. Bjelonic's earlier wheeled-ANYmal works, Swiss-Mile, Ascento RL, Diablo and Unitree B2W papers were not reached within the tool budget, so I have no exact wheel ranges from them.
- I found no published per-wheel rolling or torsional friction randomisation range for a wheeled-legged robot. The mjlab Go1 numbers are for feet.
- No wheeled-legged RL paper with numeric wheel torque-speed curves was found. Isaac Lab's DC-motor actuator saturation model exists, but I did not verify its form or parameters here.

## Q2. What does the MuJoCo documentation say about condim 3/4/6, torsional and rolling friction units, solref/solimp, and MuJoCo Warp vs CPU MuJoCo differences?

### Takeaway
In MuJoCo, condim 4 adds torsional friction and condim 6 adds rolling friction. Both coefficients have units of length, and in an elliptic cone they share one budget with sliding friction. Because the wheel geom has `priority=1`, its condim and its 5 coefficients win over the ground's. MuJoCo Warp supports the same contact model (condim 6, elliptic cones), so you can train on the evaluator's contact. The main MJWarp-specific risks are `nconmax`/`njmax` sizing and the unsupported PGS solver and IMPLICITFAST integrator.

### Cited Findings
**condim semantics and units**
- Elliptic and pyramidal row counts per condim:

  | condim | elliptic rows | pyramidal rows |
  |---|---|---|
  | 3 | 3 | 4 |
  | 4 | 4 | 6 |
  | 6 | 6 | 10 |

  — [MuJoCo Computation: Contact](https://mujoco.readthedocs.io/en/stable/computation/index.html)
- condim 3 is "a regular frictional contact, which can generate normal force as well as a tangential friction force opposing slip". — [MuJoCo Computation](https://mujoco.readthedocs.io/en/stable/computation/index.html)
- condim 4 adds "torsional friction torque opposing rotation around the contact normal". "Torsional friction coefficients have units of length which can be interpreted as the diameter of the surface contact patch." — [MuJoCo Computation](https://mujoco.readthedocs.io/en/stable/computation/index.html)
- condim 6 "adds rolling friction"; it "can be used to model rolling friction between tires and a road, and in general to stabilize contacts". "Rolling friction coefficients also have units of length which can be interpreted as the depth of the local deformation within which energy is dissipated." — [MuJoCo Computation](https://mujoco.readthedocs.io/en/stable/computation/index.html)
- condim cannot be 2 or 5, because tangential and rolling directions come in pairs. Coefficients within a pair can differ ("can be used to model skating"). — [MuJoCo Computation](https://mujoco.readthedocs.io/en/stable/computation/index.html)
- The Modeling chapter's own wording differs slightly: it says `friction[1]` and `friction[2]` "have units of *length* (contact-patch radii)" (radius, where the Computation chapter says diameter for torsional). It recommends condim 4 or 6 for "curved objects that should settle on flat surfaces rather than roll indefinitely (raising rolling friction[2] from its 0.0001 default when needed)", keeping 3 elsewhere. — [MuJoCo modeling.rst source](https://github.com/google-deepmind/mujoco/blob/main/doc/modeling.rst)
- Geom `friction` defaults to "1 0.005 0.0001" (sliding, torsional, rolling) and `condim` defaults to 3. — [MuJoCo XML reference: geom friction](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom-friction)

**Friction cones**
- Elliptic cone: f₁ ≥ 0 and f₁² ≥ Σᵢ fᵢ²/μᵢ₋₁², where f₁ is the normal force and the other components are the 2 tangential forces, 1 torsional torque and 2 rolling torques. — [MuJoCo Computation: Friction cones](https://mujoco.readthedocs.io/en/stable/computation/index.html)
- `cone` defaults to "pyramidal". "Elliptic cones are a better model of the physical reality, but pyramidal cones sometimes make the solver faster and more robust." — [MuJoCo XML reference: option/cone](https://mujoco.readthedocs.io/en/stable/XMLreference.html#option-cone)
- `impratio` (default 1) sets the frictional-to-normal impedance ratio for elliptic cones. Values above 1 make friction "harder", reducing slow slippage "without increasing the actual friction coefficient". — [MuJoCo XML reference: option/impratio](https://mujoco.readthedocs.io/en/stable/XMLreference.html#option-impratio)
- Under pyramidal cones, "facet regularization scales as μ², severely ill-conditioning tiny-friction contacts". Use `cone="elliptic"` if very low friction is needed. — [MuJoCo modeling.rst source](https://github.com/google-deepmind/mujoco/blob/main/doc/modeling.rst)

**Mixing rules (wheel vs ground)**
- condim: "If one of the two geoms has higher priority, its condim is used. If both geoms have the same priority, the maximum of the two condims is used."
- Friction: with higher priority, "its friction coefficients are used". Otherwise "the element-wise maximum of each friction coefficient over the two geoms is used". Contacts carry 5 coefficients; geoms carry 3, which are replicated.
- solref and solimp: a weighted average by `solmix` when priorities are equal.
- `margin` and `gap` are summed over the two geoms.
- Source for all four: [MuJoCo Modeling: Contact parameters](https://mujoco.readthedocs.io/en/stable/modeling.html)

**solref and solimp**
- `solref` defaults to "0.02 1" (timeconst, dampratio). "The timeconst parameter should be at least two times larger than the simulation time step", and dampratio 1 means critical damping. Negative values use a "direct" stiffness and damping format. — [MuJoCo Modeling](https://mujoco.readthedocs.io/en/stable/modeling.html)
- `solimp` defaults to "0.9 0.95 0.001 0.5 2" (dmin, dmax, width, midpoint, power). The impedance varies smoothly as penetration r goes from 0 to width. — [MuJoCo Modeling](https://mujoco.readthedocs.io/en/stable/modeling.html)
- Docs advice for stiff, non-slipping contacts: "use elliptic cones, large impratio, and the Newton algorithm with very small tolerance". — [MuJoCo Modeling](https://mujoco.readthedocs.io/en/stable/modeling.html)

**Cylinder-plane collision (relevant to wheels)**
- MuJoCo's `mjc_PlaneCylinder` builds up to two contacts at the end-disk points nearest the plane, then tries to "add triangle points on side closer to plane". It returns `cnt` contacts. — [engine_collision_primitive.c](https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_collision_primitive.c)
- MJWarp's `plane_cylinder` returns up to 4 contacts (`wp.vec4` distances, `mat43f` positions), following the same structure ("Project, make sure axis points toward plane…"). — [mujoco_warp collision_primitive_core.py](https://github.com/google-deepmind/mujoco_warp/blob/main/mujoco_warp/_src/collision_primitive_core.py)
- Primitives (sphere, capsule, box, cylinder) have "dedicated pair functions … much cheaper than generic convex mjc_Convex CCD". — [MuJoCo modeling.rst source](https://github.com/google-deepmind/mujoco/blob/main/doc/modeling.rst)

**MuJoCo Warp vs CPU MuJoCo**
- MJWarp "supports the same features as MuJoCo with the following exceptions":
  - `IMPLICITFAST` midpoint integrator feature not supported
  - `PGS` solver not yet supported (`noslip` not supported with the discrete integrator)
  - `PLUGIN` actuators and sensors not supported
  - flex is experimental
  - no differentiability yet
  — [mujoco_warp README](https://github.com/google-deepmind/mujoco_warp)
- MJWarp needs explicit `nconmax`/`naconmax` (contacts) and `njmax` (constraints per world). Per-world contacts may exceed `nconmax` if the global total fits, but "the number of constraints per world is strictly limited by njmax". These values are not parsed from the XML `size` element. — [MJWarp docs](https://mujoco.readthedocs.io/en/latest/mjwarp/index.html)
- Reducing MJWarp `iterations` and `ls_iterations` may improve speed, but should be secondary to tuning nconmax and njmax. — [MJWarp docs](https://mujoco.readthedocs.io/en/latest/mjwarp/index.html)
- mjlab exposes the Isaac Lab manager-based API on top of MJWarp. — [mujoco_warp README](https://github.com/google-deepmind/mujoco_warp)

### Inferences
- (Inference from the elliptic-cone definition.) With condim 6, sliding force, torsional torque and rolling torque share a single cone: (f_t/μ)² + (τ_spin/μ_spin)² + (τ_roll/μ_roll)² ≤ N². A wheel that rolls continuously saturates its rolling component at up to μ_r·N. That leaves less tangential traction than condim 3 gives for the same normal force, besides the direct braking torque. A pyramidal cone couples the components additively (L1). Either way, condim 6 changes both drag and traction.
- (Inference.) Because the wheel has `priority=1`, the ground's condim and friction are ignored for wheel contacts. Whatever you randomise must therefore be the wheel geom's 3 friction values (as mjlab does per axis for Go1 feet), not the terrain's.
- (Inference from the code structure.) An upright cylinder on a plane gets about 2 contacts at the bottom of each end disk, 0.054 m apart on DHAV. Each carries its own condim-6 rows, so per-wheel rolling drag sums to μ_r·N_total. The lateral spacing also adds a yaw-resisting moment from sliding friction, on top of the torsional term. This is a plausible source of turning and drift differences between condim 3 and condim 6.
- (Inference.) condim 6 needs 6 constraint rows per contact (elliptic) versus 3 for condim 3, or 10 versus 4 under pyramidal cones. With about 8 wheel contacts plus leg contacts, `njmax` must be sized for it in MJWarp, or constraints overflow or error out.
- (Inference.) The DHAV evaluator's solimp width of 0.001 is MuJoCo's default. If training uses mjlab-style `solimp=(0.9, 0.95, 0.023)` or `solref=(0.01, 1)`, the wheels sink and slip differently from the evaluator. Match solref, solimp, cone and impratio exactly, as well as condim.

### Gaps
- I did not confirm which `cone`, `impratio` and solver the DHAV evaluator uses. The repo contains several `<option>` lines (elliptic with impratio 10 or 100, CG solver, among others), and I did not attribute them to the evaluator file.
- I found no documentation of float32 vs float64 numerical differences between MJWarp and CPU MuJoCo for contacts. No MJWarp-vs-MuJoCo contact-parity benchmark was found.

## Q3. What std bounds and entropy coefficients do PPO locomotion papers and codebases use, and is there evidence that annealing std improves final precision or robustness?

### Takeaway
The standard locomotion PPO defaults are init std 1.0, a learned state-independent std, entropy coefficient 0.01, and an adaptive learning rate with KL 0.01 (legged_gym, mjlab, robot_lab Go2-W). Some groups lower init std to 0.5–0.8 and add a std floor of 0.05–0.15. The broad empirical study found no benefit from state-dependent std and no significant benefit from entropy regularisers. I found no controlled study showing that annealing std at the end of training improves gait precision. The evidence is indirect: lower-noise fine-tuning, and one weak case where a mean policy failed because the agent had learned to rely on its noise. A hard std clamp in current rsl_rl can freeze std at the cap, which matters for your hip and wheel std pinned at 0.5.

### Cited Findings
**Defaults in codebases**
- legged_gym: `init_noise_std = 1.0`, `entropy_coef = 0.01`, `learning_rate = 1e-3`, `schedule = 'adaptive'`, `desired_kl = 0.01`, `clip_param = 0.2`, `gamma = 0.99`, `lam = 0.95`, 5 epochs, 4 minibatches, `num_steps_per_env = 24`, actor [512, 256, 128] ELU. — [legged_gym legged_robot_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py)
- mjlab Go1 velocity: `init_std: 1.0`, `std_type: "scalar"`, `entropy_coef=0.01`, `learning_rate=1e-3`, adaptive schedule, `desired_kl=0.01`. — [mjlab go1/rl_cfg.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/config/go1/rl_cfg.py)
- robot_lab Go2-W (wheeled): `GaussianDistributionCfg(init_std=1.0)`, `entropy_coef=0.01`, `learning_rate=1e-3`, `desired_kl=0.01`, `max_iterations=20000` (5000 in a subclass). — [robot_lab Go2-W rsl_rl_ppo_cfg.py](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/unitree_go2w/agents/rsl_rl_ppo_cfg.py)
- Wheel-Legged-Gym: `init_noise_std = 0.5`, `entropy_coef = 0.01`. — [Wheel-Legged-Gym config](https://github.com/clearlab-sustech/Wheel-Legged-Gym/blob/master/wheel_legged_gym/envs/base/legged_robot_config.py)

**rsl_rl std parameterisation (current main)**
- `GaussianDistribution(init_std=1.0, std_range=(1e-6, 1e6), std_type="scalar"|"log", learn_std=True)`. For "scalar", `std = self.std_param.clamp(std_range[0], std_range[1])`; for "log", `log_std_param.clamp(log range)` then exp. `learn_std=False` fixes std at `init_std`.
- `HeteroscedasticGaussianDistribution` provides a state-dependent std head, also clamped to `std_range`.
- `deterministic_output()` returns the mean, which is the export path for deployment.
- Source for all three: [rsl_rl modules/distribution.py](https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/modules/distribution.py)

**Empirical study (Andrychowicz et al., "What Matters in On-Policy RL?", 250k agents)**
- Recommends starting with a small std: "Initialize the last policy layer with 100× smaller weights", "Use softplus to transform network output into action standard deviation and add a (negative) offset to its input to decrease the initial standard deviation of actions."
- "No clear benefits if the standard deviation of the policy is learned for each state"; the minimum std "seems to matter little, if it is not set too large".
- On regularisers, including the entropy bonus: "We do not find evidence that any of the investigated regularizers helps significantly." Careful initialisation may make the entropy bonus redundant (HalfCheetah is the exception).
- Performance is measured "with the stochastic policy".
- Source for all four: [ar5iv 2006.05990, Sec. 3.2 and 3.8](https://ar5iv.labs.arxiv.org/html/2006.05990)

**Std floors, lower-noise fine-tuning and schedules (search-result snippets, full text not verified)**
- SoFTA humanoid: init noise std 0.8 (lower body) and 0.6 (upper body); "std threshold" 0.15 (lower body) and 0.10 (upper body, which needs precise end-effector control). — [SoFTA paper](https://lecar-lab.github.io/SoFTA/resources/Main-Paper.pdf) (snippet)
- MoE-Loco PPO: clip min std 0.05, entropy coef 0.01, desired KL 0.01. — [arXiv 2503.08564](https://arxiv.org/pdf/2503.08564) (snippet)
- "Parkour in the wild": RL fine-tuning of a distilled policy works only after reducing the initial RL std (plus action noise during distillation). Without that, performance "steadily degrades once the RL loss is applied". — [arXiv 2505.11164](https://arxiv.org/html/2505.11164v1) (snippet)
- RSL-RL SAC report: initial action std 1.0 for PPO versus 0.15 for SAC. SAC instability is attributed partly to "action space miscalibration". — [arXiv 2605.24975](https://arxiv.org/html/2605.24975v1) (snippet)
- GPO grows the action bounds during training through a tanh transform (a schedule on action range, not std). — [GPO (ResearchGate)](https://www.researchgate.net/publication/400178379_GPO_Growing_Policy_Optimization_for_Legged_Robot_Locomotion_and_Whole-Body_Control) (snippet)
- Weak, anecdotal evidence (a GitHub PR, not a paper): a hexapod PPO policy moved only under exploration noise and stood still with the deterministic mean, because the learned std rose and the policy exploited it. A small oscillation stayed invisible because the noise was about 5× its amplitude. The fix included a declared linear std schedule. — [hexapod-cupi PR #59](https://github.com/Cornell-Physical-Intelligence/hexapod-cupi/pull/59) (snippet)

**Gait asymmetry**
- Su et al. (IROS 2024): vanilla PPO on symmetric legged robots develops "asymmetric and aperiodic behaviors" (a staggered biped gait, asymmetric turning, foot dragging on slopes, about 50% slower slope walking). Mirror data augmentation (PPOaug) and hard equivariance (PPOeqic) fix much of it, and PPOaug is more robust to slight hardware asymmetry. — [arXiv 2403.17320](https://arxiv.org/pdf/2403.17320) (snippet); rsl_rl ships a symmetry extension (`rsl_rl/extensions/symmetry.py`) — [rsl_rl repo](https://github.com/leggedrobotics/rsl_rl)

### Inferences
- (Inference from the rsl_rl code plus standard PyTorch autograd behaviour, where clamp passes zero gradient outside its bounds; not separately sourced.) When `std_param` drifts past the upper `std_range` bound, both the entropy gradient and the PPO surrogate gradient on that parameter become zero. The std then stays frozen at the cap even if the surrogate "wants" it lower. Hip and wheel std "pinned at 0.5" may be this artifact rather than a preferred optimum. Check the raw `std_param` (or `log_std_param`) values: if they sit above 0.5, lowering the cap to 0.4 just moves the freeze point. Instead, reset the parameter inside the range, or use a smooth bound such as softplus or tanh-scaled log-std.
- (Inference, Gaussian algebra.) Entropy per action dimension is ½·log(2πe·σ²), so its gradient with respect to log σ is 1, independent of σ. An entropy coefficient c pushes every log σ up by a constant c at all stages of training. Cutting c from 0.003 to 0.001 cuts that push 3×, but never removes it. Only `learn_std=False` with a schedule, or a floor-to-target anneal, gives deterministic control of late-training noise.
- (Inference.) Independent per-joint noise is symmetric in expectation, so σ = 0.5 by itself should not bias drift direction. A policy trained under large hip noise can, however, learn a mean that is "robust-but-sloppy" (the hexapod case). Any left-right asymmetry PPO learns (Su et al.) then shows up undamped in the deterministic mean. Mirror augmentation targets the asymmetry directly, and std annealing targets the sloppiness.
- (Inference.) Deterministic mean evaluation (`deterministic_output`) is standard for deployment, but training rollouts (and Andrychowicz's metrics) use stochastic actions. A short final phase at low fixed std (for example 0.1–0.2, inside the 0.05–0.15 floors used by SoFTA and MoE-Loco) aligns the training distribution with deterministic evaluation. No source here shows quantitatively that this improves top speed or gait precision.

### Gaps
- No controlled study was found that compares end-of-training std annealing against learned std for legged or wheeled-legged gait precision, top speed or lateral drift.
- No source quantified the link between residual exploration noise and lateral drift specifically. Su et al. report asymmetry and turning effects, not drift in m/s.
- Exact `entropy_coef` and `init_std` values for Lee et al. 2024, the Go2-W racing paper and ATRos were not reported in the accessible text.

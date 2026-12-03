# 213 — Literature for "optimise the teacher rule, then distil" (verified online 3 Dec)

Each entry was checked on arXiv, the publisher page or Crossref. ★ = cite first. No paper found does our whole loop
(search a hand-written low-dimensional correction around a trained locomotion policy, distil, repeat).

## 1. Bayesian optimisation of gait / controller parameters on legged robots
- ★ Lizotte, Wang, Bowling, Schuurmans (2007). Automatic Gait Optimization with Gaussian Process Regression. IJCAI.
  https://www.ijcai.org/Proceedings/07/Papers/152.pdf — GP fitted to all noisy gait trials on an AIBO, next gait
  chosen globally. Same robot family as Kohl & Stone; the direct precedent for a surrogate instead of one-at-a-time.
- ★ Calandra, Seyfarth, Peters, Deisenroth (2016). Bayesian optimization for learning gaits under uncertainty. Annals
  of Mathematics and AI 76:5-23. https://doi.org/10.1007/s10472-015-9463-9 — comparison of acquisition functions and
  noise models for gait parameters on a real biped.
- Tesch, Schneider, Choset (2011). Using response surfaces and expected improvement to optimize snake robot gait
  parameters. IROS. https://doi.org/10.1109/IROS.2011.6095076
- Rai, Antonova, Song, Martin, Geyer, Atkeson (2018). Bayesian Optimization Using Domain Knowledge on the ATRIAS
  Biped. ICRA. https://arxiv.org/abs/1709.06047 — BO in a space of gait features from simulation.
- Rai, Antonova, Meier, Atkeson (2019). Using Simulation to Improve Sample-Efficiency of Bayesian Optimization for
  Bipedal Robots. JMLR 20(49). https://arxiv.org/abs/1805.02732
- ★ Widmer, Kang, Sukhija, Hübotter, Krause, Coros (2023). Tuning Legged Locomotion Controllers via Safe Bayesian
  Optimization. CoRL. https://arxiv.org/abs/2306.07092 — safe BO with gait as context on a Unitree Go1.

## 2. Constrained and safe Bayesian optimisation
- ★ Gardner, Kusner, Xu, Weinberger, Cunningham (2014). Bayesian Optimization with Inequality Constraints. ICML.
  https://proceedings.mlr.press/v32/gardner14.html — expected improvement x probability that every constraint holds.
- ★ Gelbart, Snoek, Adams (2014). Bayesian Optimization with Unknown Constraints. UAI. https://arxiv.org/abs/1403.5607
- ★ Letham, Karrer, Ottoni, Bakshy (2019). Constrained Bayesian Optimization with Noisy Experiments. Bayesian
  Analysis 14(2). https://arxiv.org/abs/1706.07094 — noisy EI, noisy constraints, batches. Best single match.
- ★ Berkenkamp, Krause, Schoellig (2023). Bayesian optimization with safety constraints: safe and automatic parameter
  tuning in robotics. Machine Learning 112(10). https://arxiv.org/abs/1602.04450 — SafeOpt with several constraints
  (SafeOpt-MC); the right citation next to the 2015 paper.
- Sui, Zhuang, Burdick, Yue (2018). Stagewise Safe Bayesian Optimization with Gaussian Processes. ICML.
  https://arxiv.org/abs/1806.07555
- ★ Eriksson, Poloczek (2021). Scalable Constrained Bayesian Optimization. AISTATS. https://arxiv.org/abs/2002.08526
  — SCBO: trust region + Thompson sampling, black-box constraints, large batches, 10-30+ parameters.

## 3. High-dimensional and batch BO
- ★ Eriksson, Pearce, Gardner, Turner, Poloczek (2019). Scalable Global Optimization via Local Bayesian Optimization
  (TuRBO). NeurIPS. https://arxiv.org/abs/1910.01739
- ★ Balandat et al. (2020). BoTorch: A Framework for Efficient Monte-Carlo Bayesian Optimization. NeurIPS.
  https://arxiv.org/abs/1910.06403 — software citation.

## 4. Evolution strategies
- ★ Hansen, Ostermeier (2001). Completely Derandomized Self-Adaptation in Evolution Strategies (CMA-ES). Evolutionary
  Computation 9(2). https://doi.org/10.1162/106365601750190398
- Hansen (2016). The CMA Evolution Strategy: A Tutorial. https://arxiv.org/abs/1604.00772
- Arnold, Hansen (2012). A (1+1)-CMA-ES for constrained optimisation. GECCO. https://doi.org/10.1145/2330163.2330207
- Atamna, Auger, Hansen (2016). Augmented Lagrangian Constraint Handling for CMA-ES. PPSN.
  https://doi.org/10.1007/978-3-319-45823-6_17
- ★ Gehring et al. (2016). Practice Makes Perfect: An Optimization-Based Approach to Controlling Agile Motions for a
  Quadruped Robot. IEEE RAM 23(1). https://doi.org/10.1109/MRA.2015.2505910 — CMA-ES over gait parameters, StarlETH.

## 5. Racing, multi-fidelity, paired seeds
- ★ Ng, Jordan (2000). PEGASUS: A Policy Search Method for Large MDPs and POMDPs. UAI. https://arxiv.org/abs/1301.3878
  — fixed simulator random numbers so every policy is scored on the same scenarios. The citation for paired seeds.
- ★ Heidrich-Meisner, Igel (2009). Hoeffding and Bernstein races for selecting policies in evolutionary direct policy
  search. ICML. https://doi.org/10.1145/1553374.1553426 — more rollouts only until candidates separate.
- Jamieson, Talwalkar (2016). Non-stochastic Best Arm Identification and Hyperparameter Optimization (Successive
  Halving). AISTATS. https://proceedings.mlr.press/v51/jamieson16.html
- Li, Jamieson, DeSalvo, Rostamizadeh, Talwalkar (2018). Hyperband. JMLR 18. https://arxiv.org/abs/1603.06560
- Kandasamy, Dasarathy, Oliva, Schneider, Póczos (2016). Gaussian Process Bandit Optimisation with Multi-fidelity
  Evaluations. NIPS. https://arxiv.org/abs/1603.06288
- Marco et al. (2017). Virtual vs. Real: Trading Off Simulations and Physical Experiments in RL with Bayesian
  Optimization. ICRA. https://arxiv.org/abs/1703.01250

## 6. Sensitivity analysis
- ★ Campolongo, Cariboni, Saltelli (2007). An effective screening design for sensitivity analysis of large models.
  Environmental Modelling & Software 22(10). https://doi.org/10.1016/j.envsoft.2006.10.004 — Morris with μ*.
- Saltelli et al. (2010). Variance based sensitivity analysis of model output. Computer Physics Communications
  181(2). https://doi.org/10.1016/j.cpc.2009.09.018 — Sobol indices, interactions.

## 7. The teacher -> student loop
- ★ Ross, Gordon, Bagnell (2011). A Reduction of Imitation Learning and Structured Prediction to No-Regret Online
  Learning (DAgger). AISTATS. https://arxiv.org/abs/1011.0686
- ★ Silver et al. (2017). Mastering the game of Go without human knowledge. Nature 550.
  https://doi.org/10.1038/nature24270 — search as the policy-improvement operator, network trained to match it.
- ★ Levine, Koltun (2013). Guided Policy Search. ICML. https://proceedings.mlr.press/v28/levine13.html — an optimiser
  supplies better behaviour that a network absorbs.
- Lee, Hwangbo, Wellhausen, Koltun, Hutter (2020). Learning Quadrupedal Locomotion over Challenging Terrain. Science
  Robotics 5(47). https://arxiv.org/abs/2010.11251
- Chen, Zhou, Koltun, Krähenbühl (2019). Learning by Cheating. CoRL. https://arxiv.org/abs/1912.12294
- Iscen et al. (2018). Policies Modulating Trajectory Generators. CoRL. https://arxiv.org/abs/1910.02812
- Silver, Allen, Tenenbaum, Kaelbling (2018). Residual Policy Learning. https://arxiv.org/abs/1812.06298
- Johannink et al. (2018). Residual Reinforcement Learning for Robot Control. https://arxiv.org/abs/1812.03201
- Schmitt et al. (2018). Kickstarting Deep Reinforcement Learning. https://arxiv.org/abs/1803.03835 — distillation
  loss added to the RL loss.
- Rusu et al. (2015). Policy Distillation. https://arxiv.org/abs/1511.06295

## 8. Black-box search of a low-dimensional input of a frozen policy (closest to our search step)
- ★ Yu, Liu, Turk (2019). Policy Transfer with Strategy Optimization. ICLR. https://arxiv.org/abs/1810.05751 —
  policy with an extra low-dimensional input; weights frozen; CMA-ES over that input for task return.
- Yu, Kumar, Turk, Liu (2019). Sim-to-Real Transfer for Biped Locomotion. IROS. https://arxiv.org/abs/1903.01390 —
  the same with BO on a real biped.
- ★ Yu, Tan, Bai, Coumans, Ha (2020). Learning Fast Adaptation with Meta Strategy Optimization. RA-L.
  https://arxiv.org/abs/1909.12995 — BO over the input inside the training loop, Minitaur.
- Peng et al. (2020). Learning Agile Robotic Locomotion Skills by Imitating Animals. RSS. https://arxiv.org/abs/2004.00784
- Cully, Clune, Tarapore, Mouret (2015). Robots that can adapt like animals. Nature 521. https://arxiv.org/abs/1407.3501
- Kumar, Fu, Pathak, Malik (2021). RMA: Rapid Motor Adaptation for Legged Robots. RSS. https://arxiv.org/abs/2107.04034
  (contrast: inferred online, no search)
- Raffin et al. (2022). Learning to Exploit Elastic Actuators for Quadruped Locomotion. https://arxiv.org/abs/2209.07171
  — black-box optimised gait generator first, RL correction second (our order reversed).
- Gangopadhyay, Dasgupta (2021). Counterexample Guided RL Policy Refinement Using Bayesian Optimization. NeurIPS.
  https://proceedings.neurips.cc/paper/2021/hash/c0e19ce0dbabbc0d17a4f8d4324cc8e3-Abstract.html

## Not verified (do not cite without checking)
Glasserman & Yao 1992 (common random numbers); Kandasamy et al. 2017 (continuous fidelities); Sobol' 2001;
F-Race / irace; Hansen et al. 2009 (uncertainty handling in CMA-ES); venues of Johannink et al., Residual Policy
Learning and Kickstarting (only arXiv confirmed); ICLR venue of Yu, Liu, Turk 2019 (PDF verified, venue from memory).

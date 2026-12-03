# 226 — Cost-of-transport literature for DHAV-Hy

At 1–3 m/s, holding torque accounts for 99–100% of DHAV-Hy’s leg copper-loss proxy.

## 1. Go2-W hardware evidence on hip loading

Takaaki Matsuzawa, Kiyoshi Irie, Tomoaki Yoshida, Taro Suzuki, Yoshitaka Hara, and Masahiro Tomono (2026). “Long-distance real-world navigation of the legged-wheeled robot Go2-W using deep reinforcement learning.” *ROBOMECH Journal* 13, article 31. [Publisher full text](https://link.springer.com/article/10.1186/s40648-026-00363-4)

In straight travel, wheels drifted outward from beneath the hip axes as hip torque climbed. A proprioceptive policy periodically lifted the feet to reset wheel placement. Hip torque squared averaged ~0.4× stock, while the sum across joint groups rose to ~1.15× (Table 5, SDK estimates). Stock hips approached 85 °C. Learned-policy leg motors levelled off at ~42–62 °C. Battery CoT and sprint retention are unverified.

**For DHAV-Hy.** Log lateral contact-patch offset from the hip axis with realized hip angle. For fixed-height fore–aft IK probes, log wheel-to-hip longitudinal offset and front/rear normal loads. Rank by all-actuator electrical energy and use per-group holding torque squared to spot load redistribution.

## 2. ANYmal actuator losses in the RL objective

Filip Bjelonic, Fabian Tischhauser, and Marco Hutter (2026). “Towards bridging the gap: Systematic sim-to-real transfer for diverse legged robots.” *The International Journal of Robotics Research*, online 31 July 2026. [Journal article](https://journals.sagepub.com/doi/abs/10.1177/02783649261459628) · [Full text, equations and track tables](https://arxiv.org/html/2509.06342v2)

They fit joint dynamics and train with motor-weighted Joule loss, signed shaft power with discounted regen, and a potential-energy term. At a 1.0 m/s track command, the straighter-kneed ANYmal D gait achieved full CoT 1.27, 556 W and 0.850 m/s versus ANYmal C’s 1.86, 723 W and 0.740 m/s (Tables 3–4). The ~32% CoT difference spans different platforms and ambient temperatures. The reward’s isolated effect on CoT and top speed is unverified.

**For DHAV-Hy.** Use per-motor `I²R ≈ R·τ²/(N·Kt)²` (output torque `τ`, gear ratio `N`, ideal gearbox). Log positive and absorbed shaft work. Start with zero regen credit and test ranking sensitivity to regen and motor-loss coefficients. Validate with standing watts and pack CoT `∫ V·I dt / (m·g·distance)` at matched achieved speeds. Fade stance offsets and any fallback energy reward to zero above rolling speed (~4 m/s). Check paired 100 m time and peak speed for teacher and student because launch crosses the active band.

## Runners-up

- **Yang et al. (arXiv:2601.10723)** — A 50 Hz predictor switches a wheeled Go1 between driving and trotting before residual RL. Tracking comparisons cover forward commands up to 1 m/s, and their hardware power metric is joint mechanical power. [Preprint](https://arxiv.org/html/2601.10723v1)
- **Lee et al. (2024)** — Swiss-Mile driving spreads the load across four legs, with ~0.01 mechanical CoT from the legs and 16% lower mean summed leg torque squared than legged ANYmal. [Accepted paper](https://arxiv.org/pdf/2405.01792)
- **Kanaan et al. (2026)** — Standing Go1 posture and torque optimization yields up to 50% lower torque demand under load versus position control. The protocol also changes the control mode and gains. [Paper](https://doi.org/10.1002/adrr.202500178)
- **Peri et al. (2025)** — Projecting the energy gradient against the task gradient cut mean battery current by ~20% versus a tuned torque penalty on Go2 at a 0.5 m/s walking command. Achieved-speed equivalence is unverified. [CoRL paper](https://proceedings.mlr.press/v305/peri25a.html)
- **Hwangbo et al. (2019)** — Learned ANYmal control used 78.1 versus 97.3 W mechanical power and tracked better on identical commands. At comparable measured speeds, it used less mechanical power than the flying trot (Fig. 2D). [Published paper](https://me336.ancorasir.com/wp-content/uploads/2023/03/Team9-1stPaperReview-Paper-2019LearningAgileAndDynamic.pdf#page=4)
- **Seok et al. (2015)** — Regenerative MIT Cheetah reached ~6 m/s at 973 W pack draw and CoT 0.5. Motor heat accounted for 76% of energy. [Author manuscript](https://dspace.mit.edu/entities/publication/26489ffa-c684-4d0f-bb38-d28ddf99efbe)

# 227 — What the CoT papers change in objective 3

1. **Nai and Bjelonic.** Agree that pack measurements should decide. Nai’s clipped shaft-power-plus-copper proxy often reversed the Go1 battery ranking. Bjelonic’s fitted dynamics and richer reward (motor-weighted copper loss, discounted regen, potential energy) accompanied lower track CoT across ANYmal variants. That comparison leaves same-robot policy ranking untested. Inverter losses and dynamics mismatch are plausible contributors to Nai’s result. The LSTM’s success leaves the cause unresolved, and subtracting a common idle baseline preserves equal-duration power rankings. [Nai §VI](https://arxiv.org/html/2502.10956) · [Bjelonic §§2.3, 4.2](https://arxiv.org/html/2509.06342v2)
2. **Matsuzawa.** A lateral contact offset could explain m18v’s ~4.5 Nm at ~+1° and 1 m/s. Test whether the signed hip-axis contact moment explains the measured torque, including lateral force as well as normal load. Aim H at the feasible loaded torque minimum. Fore–aft alignment is an X probe, since thigh/calf loads can shift. Go2-W lowered hip torque squared while increasing the sum across joint groups. [Matsuzawa, Table 5](https://link.springer.com/article/10.1186/s40648-026-00363-4)
3. **Kanaan.** Use statics to seed standing and low-speed cruise, then verify the cruise prediction in motion. The standing result also involved optimized feedforward and changed gains. Use the worst load cell for robustness and the frozen mission for energy. [Kanaan §§3–4](https://doi.org/10.1002/adrr.202500178)
4. **Peri.** Prefer projection if fine-tuning becomes necessary. The energy update preserves the estimated task objective to first order. Go2 drew ~20% less current than with the tuned torque-penalty policy at a 0.5 m/s walking command. Keep paired gates on achieved speed. [Peri §§3.2, 4.2](https://arxiv.org/html/2509.01765v1)

## Changes to 225 in priority order

1. **Speed** — Remove numeric loss allowances. Report paired deltas and uncertainty for dash peak and 100 m time at 0/20 ms and achieved cruise speed. Prefer parity or gains. If every qualified option slows down, surface the smallest losses.
2. **Team logging** — For every hardware run, request synchronized pack V/I, policy ID, actuator torques/speeds, commands and achieved speed/distance, plus motors-idle draw and per-actuator R, Kt, gearing and drive/regen data.
3. **Measures** — Log signed lateral and fore–aft contact offsets from each FK hip axis, contact forces and hip-axis moments, plus physics-rate torque squared and positive/absorbed work across legs and wheels.
4. **Targets** — Probe around constrained MJCF seeds for H and front/rear X, preserving parent wheel gap, track and support. Replace zero-angle targets and drop sprint posture targets by fading offsets to zero by ~4 m/s.
5. **Panel** — Probe standing, 1/3 m/s and paired dashes first. Check survivors under multidirectional pushes, 10 kg front/rear/side payloads and 15° slope. Report worst-cell torque and any vetoes.
6. **Sim gate** — Keep mission/per-band bounds, hard vetoes and student retention. Shortlist gains above paired noise that survive motor-loss and regen sensitivity.
7. **Hardware gate** — Alternate parent and 2–4 finalists in same-robot A/B blocks. At matched achieved speeds report gross and idle-subtracted pack CoT from integrated V×I, standing watts and paired dash deltas.

Proceed with sim probes and shortlisting. Reserve battery ranking and the final energy claim for hardware.

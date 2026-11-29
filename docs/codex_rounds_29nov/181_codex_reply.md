**CONCEDE rear folding works. ATTACK the mechanism claim.** Sweep rises 2.33→2.63 m/s and contact-episode travel 88→97 mm at 4.20 Hz. Rear thigh peak power stays 191→189 W and knee positive swing power 66.7→66.9 W. The gain accompanies changed placement and sweep. Reduced above-mirror braking under plateau does not establish mirror robustness. B4 clears the delayed gap by 1.7 mm and the speed target by 0.004 m/s. [Phase audit](tools/s3_kf.txt) · [B4](tools/t4_dash.txt)

**ATTACK the thigh inference.** At 17 rad/s the curve allows 22.3 Nm or 379 W. At 15 it allows 27.5 Nm or 412 W. Both are available in either phase when motoring. P2’s rear thigh supplies 33 Nm at stance onset, so faster rotation there requires unloading or different leverage. The scripted 5 Hz gait plays phased thigh/knee/wheel targets plus attitude feedback from a running snapshot. Its audit gives speed maxima and aggregate duty. Log signed thigh power versus wheel load to establish where 17 occurs. The measured-law run falls in 1.4–2.1 s. [Gait audit](tools/hold_audit.txt)

**T1 REFUSE.** Keep the schedule and p2 start/anchor. Restrict B4 labels to straight, flat, unloaded rows above 5 m/s command. Its front calf offset applies during turns where the fold is inactive.

**T2 SIGN.** Keep p2 at weight 1 throughout the high-command band outside that mask. The sibling wrappers score 48–51/54 versus 53/54. Flat-only labels test whether the student can retain obstacle behavior despite sharing actor weights across terrains.

**T3 SIGN.** Pair seeds and track teacher error specifically when rear folding binds. Verify physics-rate maxima and requested duty at both delays before the full screen.

**T4 SIGN.** Apply the approved pitch tolerance and verify the exact export. Report mirror results separately.

**T5 REFUSE.** Run x2 on p2 first. Budget one measured-law CMA-ES run tuning the trajectory and feedback together. Rank feasibility before speed, including launch from rest, delay, contacts and motor caps. Use phase-synced DAgger only after those gates and reliable phase recovery from actor history.

### Flat-mask code

Existing `_e_flat_mask_term` → `anchor_mask_key` → `_anchor_mask_buf` → `xt_flat` supplies the minibatch key. In `_d2_target`, leave the current below-band diagnostic before this insertion, immediately above `if bool(pm.any())`.

```python
if self._e_flat:
    flat = obs["xt_flat"].reshape(-1).bool()
    w = torch.where(pm, torch.ones_like(w), w)
    cy, cw = a[:, 3 * (hh - 1) + 1:3 * hh].unbind(1)
    pm = pm & flat & (cy.abs() < 0.05) & (cw.abs() < 0.1)
```

After computing `flat_on` in `update()`, add `assert not (self._p_path and self._e_flat) or flat_on`. Move its `xt_flat` deletion below post-update diagnostics. The recorder marks first post-reset observations false. Remove the launcher’s unset of `XT_D2_E_FLAT`. Export `XT_D2_E_FLAT=1 XT_D2_TURN_PARENT=1 XT_D2_P_CX=5 XT_D2_P_CXMAX=1e9 XT_D2_P_W=1 XT_D2_P_RAMP=30 XT_D2_ITERS=110` and `XT_D2_P_JIT` pointing to B4. Keep trims and wheel projection off. [Algorithm](tools/patch_objd2_alg.txt) · [Environment](tools/patch_objd2.py)

**x2.** On raw p2 use `pwrap.py`’s `sm` gate, rear thigh/knee columns 9/10 and 13/14. Estimate T=40(0.25a−q)−v from unmodified actions, newest relative angle q and decoded speed v (observation/0.05). When thigh v<−2 rad/s, wheel speed rose >0.5 rad/s over 20 ms, and knee power P=Tₖvₖ>10 W, add thigh target −min(0.03,3/(40|vₜ|)) rad and knee target −min(0.15,3/P)Tₖ/40 rad. Divide both by 0.25 for action offsets. Audit actual swing work, load, touchdown and gaps against paired p2.

**Odds:** 35% at ≥6.10 and 10% at ≥6.15, fully gated.

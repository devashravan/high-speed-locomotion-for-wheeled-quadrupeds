1. **My bet is rear support geometry.** A deeper fold changes rear axle placement and support height at touchdown. Moving rear touchdown forward reduces the nose-down moment from rear vertical load. Forward thrust **below** the COM produces nose-up torque. Compare paired p2 and rear-fold strides by touchdown axle position, rear hip height and pitch-rate change. Integrate `r_z F_x − r_x F_z + M_y` about the COM by phase to distinguish the two mechanisms.

2. **Two wrapper rules.** Enable both on straight commands ≥5.5 m/s after mean wheel speed reaches 34 rad/s. Extend each rear knee target by `δ`. Solve the corresponding thigh target on the same IK branch to preserve the original axle x, `−0.25 sin(thigh) − 0.2209 sin(thigh+knee)`. Keep the solution only if it lowers the axle. Front targets stay fixed. Check measured wheel gaps because target geometry and actual geometry can diverge.

   - **Fixed extension.** Start at `δ=+0.03 rad`. Your `rc +0.03 / rt −0.015` and larger pair approximate this.
   - **Pitch feedback.** Let `u=max(0, −asin(mean(g_x))−0.03491)` using six frames of projected gravity. Use `δ=min(0.015,3u)` rad with the same axle-x constraint. Your capped kpf probe approximates this.

3. **Yes.** Use λ=1000 as the single training change with a teacher that clears the dash and obstacle gates. Compare post-ramp rear-knee copying and the full paired checkpoint gates before promotion.

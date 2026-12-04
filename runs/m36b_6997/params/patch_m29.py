"""m29 (4 Dec, objective 5; team lead: "Yes, build and smoke"). Applied on top of patch_m28.py's joint_bc output.
One switch, off by default:

XT_W9_WB="alpha,frac,ramp,weight[,wmin]"  (wmin: only rows whose W >= wmin; default 0) wheel bound RELATIVE to each transition's recorded wheel limit W (privileged, the
    xt_w8 record of patch_m28), not a fixed wheel speed (team lead: no hard thresholds tied to hardware numbers).
    On a wheel whose observed speed w (newest frame) is above frac x W (and > 5 rad/s), the forward wheel request is
    bounded: target <= w + alpha_eff x L(w) / 0.5, L(w) = 14 (1 - w/45), kd 0.5 (wcap.py law).
      - teacher label clamp: the wheel labels are clamped to the bound;
      - student hinge: + weight x mean(relu(mu_wheel - bound)^2) on every row with a recorded W;
      - alpha_eff ramps from 1.5 (no effect) to alpha over `ramp` actor updates (a sudden bound moved the wheel means
        0.8 action units in one update in Nov, joint_bc E1 comment).
    Below frac x W nothing changes (launch keeps its full wheel push).
    Logged: w9_on_frac (share of wheel entries under the bound), w9_excess (mean student excess, action units), w9_alpha.
Usage: python patch_m29.py <bc_src (m28 output)> <bc_dst>"""
import sys

bc_src, bc_dst = sys.argv[1:3]
s = open(bc_src, encoding="utf-8").read()
reps = [
    ('''        per = (mu - tgt).square().mean(dim=-1)
        bc = (w * per).sum() / (w > 0).float().sum().clamp_min(1.0)
''',
     '''        ex9 = None
        w9 = os.environ.get("XT_W9_WB", "")
        ob9 = batch.observations[:n]
        if w9 and "xt_w8" in ob9.keys():                # m29: wheel bound relative to the recorded wheel limit W
            v9 = [float(v) for v in w9.split(",")]
            al9, fr9, rp9, ww9 = v9[:4]
            wmin9 = v9[4] if len(v9) > 4 else 0.0        # m34 (4 Dec night): act only on rows with W >= wmin (m33's
            #   bound at W 28 starved the low-W stride: dash 36.5 s, no legs) - the rule's band is W 33-35
            s9 = min(max((self._updates_done - self._actor_freeze) / max(rp9, 1.0), 0.0), 1.0)
            alpha9 = 1.5 + (al9 - 1.5) * s9
            with torch.no_grad():
                a9 = ob9["actor"]
                h9 = a9.shape[-1] // ONE_STEP_WIDTH
                jv9 = h9 * 25 + 16 * (h9 - 1)
                wn9 = a9[:, jv9:jv9 + 16][:, list(WHEELS)] / 0.05
                W9 = ob9["xt_w8"].reshape(-1, 1).to(wn9.dtype)
                lim9 = 14.0 * (1.0 - wn9 / 45.0).clamp(0.05, 1.0)
                on9 = (wn9 > fr9 * W9) & (wn9 > 5.0) & (W9 >= wmin9)
                hi9 = torch.where(on9, (wn9 + alpha9 * lim9 / 0.5) / 5.0, torch.full_like(wn9, 1e6))
                tgt[:, list(WHEELS)] = torch.minimum(tgt[:, list(WHEELS)], hi9)
            ex9 = (mu[:, list(WHEELS)] - hi9).clamp(min=0.0)
            self._w9_last = (float(on9.float().mean()), float(ex9.detach().mean()), alpha9)
        per = (mu - tgt).square().mean(dim=-1)
        bc = (w * per).sum() / (w > 0).float().sum().clamp_min(1.0)
        if ex9 is not None:
            bc = bc + ww9 * ex9.square().mean()
'''),
    ('''            out["w8_buf_mean"] = float(self._w8_buf.mean())
''',
     '''            out["w8_buf_mean"] = float(self._w8_buf.mean())
            if getattr(self, "_w9_last", None) is not None:
                out["w9_on_frac"], out["w9_excess"], out["w9_alpha"] = self._w9_last
'''),
]
for a, b in reps:
    assert s.count(a) == 1, ("bc anchor", a[:60], s.count(a))
    s = s.replace(a, b)
open(bc_dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

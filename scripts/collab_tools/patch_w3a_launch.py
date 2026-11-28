"""One-off patch (25 Nov): record the launch gate per sample, reset launch state on episode end, log launch stats."""
p = r"D:\inter iit\own-fast\xterra_loco\mjlab\rl\relabel_bc.py"
s = open(p, encoding="utf-8").read()
s = s.replace("""            self._p_active = torch.zeros(t, n, device=lab.device)
        self._lab[step] = lab
        self._p_active[step] = (g > 0.05).float()
""", """            self._p_active = torch.zeros(t, n, device=lab.device)
            self._l_active = torch.zeros(t, n, device=lab.device)
        self._lab[step] = lab
        self._p_active[step] = (g > 0.05).float()
        self._l_active[step] = (self._last_launch_g > 0.05).float()
""", 1)
s = s.replace("""            self._p_d[d] = 0.0
            self._p_t[d] = 0.0
""", """            self._p_d[d] = 0.0
            self._p_t[d] = 0.0
            if self._l_dq is not None:
                self._l_dq[d] = 0.0
""", 1)
s = s.replace("""               "w3a_posture_active": float(act_all.mean())}
""", """               "w3a_posture_active": float(act_all.mean()),
               "w3a_launch_active": float(self._l_active.flatten(0, 1).mean())}
""", 1)
old = """                out["w3a_hip_err_active"] = float((mu - lab_all[ids][:, list(HIP_COLS)]).square().mean())
"""
new = old + """            lids = self._l_active.flatten(0, 1).nonzero().squeeze(1)[:8192]
            if lids.numel():
                self.actor(obs_all[lids], stochastic_output=True)
                tc = [c for pair in LEG_TC for c in pair]
                mu = self.actor.output_distribution_params[0][:, tc]
                out["w3a_launch_err_active"] = float((mu - lab_all[lids][:, tc]).square().mean())
"""
s = s.replace(old, new, 1)
open(p, "w", encoding="utf-8").write(s)
print(s.count("_l_active"), "uses of _l_active")

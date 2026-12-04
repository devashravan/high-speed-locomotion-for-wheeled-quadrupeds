"""m35 (4 Dec, objective 5, Codex 254): copy-stage side of the terrain class record. Applied on top of patch_m32.py's
joint_bc output. Active only when XT_M35=1 (the env publishes extras["m35_cls"], patch_m35.py):

1. record: each transition gets the class the env published one step earlier (the state its observation came from; a
   robot reset in that step gets 0), as the masked-anchor recorder does (Codex round 68 b). Stored as obs "xt_m35".
2. climb rows (XT_W6_SLOPE_TEACH=1): with the record, a climb row = slope column (unloaded, no push recovery) AND the
   LEAST nose-up tilt over all stored frames above XT_D2_SLOPE_BC_SIN (as VBias) AND command > 2.5. The old selector
   (newest frame only, any tile, any load) is kept only when there is no record.
3. mild rows: admitted mild-rough tiles (bit 1) with command > XT_M35_MILD_CX (default 3.0; the teacher was screened at
   command 7, its shake rule acts above 3) join the teacher rows (still band, straight and steering gates).
4. logs: d2_frac / d2_rmse of m35_climb, m35_mild, m35_old_only (old selector, not new), m35_new_only; m35_buf_slope,
   m35_buf_mild; W9 clipping of the teacher's wheel labels on climb teacher rows (m35_w9_climb_clip_frac / _mag).
Usage: python patch_m35b.py <bc_src (m32 output)> <bc_dst>"""
import sys

bc_src, bc_dst = sys.argv[1:3]
s = open(bc_src, encoding="utf-8").read()
reps = [
    # 1a. recorder
    ('''            self._w8_pending = None if m8 is None else m8.to(row8.device).float().view(-1).clone()
        super().process_env_step(obs, rewards, dones, extras)
''',
     '''            self._w8_pending = None if m8 is None else m8.to(row8.device).float().view(-1).clone()
        if os.environ.get("XT_M35", "0") == "1":                       # m35: record each transition's terrain class
            st5 = self.storage
            if getattr(self, "_m35_buf", None) is None:
                self._m35_buf = torch.zeros(st5.num_transitions_per_env, st5.num_envs, dtype=torch.int8, device=self.device)
                self._m35_pending = None
            row5 = self._m35_buf[st5.step]
            if self._m35_pending is None:
                row5.zero_()
            else:
                row5.copy_(self._m35_pending)
            m5 = extras.get("m35_cls") if extras else None
            self._m35_pending = (None if m5 is None else
                                 (m5.to(row5.device).long().view(-1) * (~dones.to(row5.device).bool().view(-1)).long())
                                 .to(torch.int8))
        super().process_env_step(obs, rewards, dones, extras)
'''),
    # 1b. expose to the BC target
    ('''        if w8_on:
            self.storage.observations["xt_w8"] = self._w8_buf.clone().unsqueeze(-1)
''',
     '''        if w8_on:
            self.storage.observations["xt_w8"] = self._w8_buf.clone().unsqueeze(-1)
        m35_on = getattr(self, "_m35_buf", None) is not None
        if m35_on:
            self.storage.observations["xt_m35"] = self._m35_buf.clone().float().unsqueeze(-1)
'''),
    # 1c. logs + cleanup after the diagnostics
    ('''        if flat_on and "xt_flat" in self.storage.observations.keys():     # kept until after the diagnostics above
''',
     '''        if m35_on:
            b5 = self._m35_buf.long()
            out["m35_buf_slope"] = float(((b5 & 1) > 0).float().mean())
            out["m35_buf_mild"] = float(((b5 & 2) > 0).float().mean())
            if getattr(self, "_m35_w9", None) is not None:
                out["m35_w9_climb_clip_frac"], out["m35_w9_climb_clip_mag"] = self._m35_w9
            if "xt_m35" in self.storage.observations.keys():
                del self.storage.observations["xt_m35"]
        if flat_on and "xt_flat" in self.storage.observations.keys():     # kept until after the diagnostics above
'''),
    # 2 + 3. climb / mild selection
    ('''                flat = obs["xt_flat"].reshape(-1).bool()
                if self._s3_all:
''',
     '''                flat = obs["xt_flat"].reshape(-1).bool()
                m35_sets = {}
                if self._s3_all:
'''),
    ('''                if os.environ.get("XT_W6_SLOPE_TEACH", "0") == "1":    # m26: climbing rows also get the teacher's labels
                    inc6 = -a[:, 6 * hh + 3 * (hh - 1)]
                    flat = flat | ((inc6 > float(os.environ.get("XT_D2_SLOPE_BC_SIN", "0.17"))) & (a[:, 3 * (hh - 1)] > 2.5))
''',
     '''                if os.environ.get("XT_W6_SLOPE_TEACH", "0") == "1":    # m26: climbing rows also get the teacher's labels
                    sin6 = float(os.environ.get("XT_D2_SLOPE_BC_SIN", "0.17"))
                    inc6 = -a[:, 6 * hh + 3 * (hh - 1)]
                    old6 = (inc6 > sin6) & (a[:, 3 * (hh - 1)] > 2.5)
                    if "xt_m35" in obs.keys():
                        # m35 (Codex 254): climb = recorded slope column (unloaded, no push recovery) AND the least nose-up
                        # tilt over all stored frames (as VBias) above the gate; mild = admitted mild-rough tile, cmd > gate
                        c35 = obs["xt_m35"].reshape(-1).round().long()
                        incm = (-a[:, 6 * hh:9 * hh:3]).min(dim=1).values
                        climb35 = ((c35 & 1) > 0) & (incm > sin6) & (a[:, 3 * (hh - 1)] > 2.5)
                        mild35 = ((c35 & 2) > 0) & (a[:, 3 * (hh - 1)] > float(os.environ.get("XT_M35_MILD_CX", "3.0")))
                        m35_sets = {"m35_climb": climb35, "m35_mild": mild35, "m35_old_only": old6 & ~climb35,
                                    "m35_new_only": climb35 & ~old6}
                        flat = flat | climb35 | mild35
                    else:
                        flat = flat | old6
'''),
    ('''                sets["pband"] = pm
''',
     '''                sets["pband"] = pm
                sets.update(m35_sets)
'''),
    # 4. W9 clipping of teacher wheel labels on climb teacher rows
    ('''                tgt[:, list(WHEELS)] = torch.minimum(tgt[:, list(WHEELS)], hi9)
''',
     '''                if "m35_climb" in sets and "pteach" in sets and bool((sets["m35_climb"] & sets["pteach"]).any()):
                    cl5 = sets["m35_climb"] & sets["pteach"]
                    clip5 = (tgt[:, list(WHEELS)] - hi9).clamp(min=0.0)[cl5]
                    self._m35_w9 = (float((clip5 > 1e-4).any(dim=1).float().mean()), float(clip5.mean()))
                tgt[:, list(WHEELS)] = torch.minimum(tgt[:, list(WHEELS)], hi9)
'''),
]
for a, b in reps:
    assert s.count(a) == 1, ("bc anchor", a[:70], s.count(a))
    s = s.replace(a, b)
open(bc_dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched", bc_dst)

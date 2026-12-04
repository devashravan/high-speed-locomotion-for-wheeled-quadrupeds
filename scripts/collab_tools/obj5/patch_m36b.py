"""m36 candidate (4 Dec, objective 5; team lead: 10 cm blocks MEAN speed >= 3, ~3.5). Applied on top of patch_m35b.py's
joint_bc output. One switch, off by default:

XT_M36_ROUGH_W=w[,cx]   copy weight on the admitted rough teacher rows (m35 mild bit, i.e. XT_M35_MILD tiles) whose
                        forward command is above cx (default 3.0): w x their weight (1 = as m35; 0.1 = PPO decides there
                        with a weak pull toward the graded teacher; 0 = pure PPO). Every other row is unchanged (flat
                        teacher rows, climbs, launch, held rows, payload).
Logged: d2_frac_m36_rough (share of rows re-weighted).
Usage: python patch_m36b.py <bc_src (m35b output)> <bc_dst>"""
import sys

bc_src, bc_dst = sys.argv[1:3]
s = open(bc_src, encoding="utf-8").read()
OLD = '''                w = torch.where(pm, torch.full_like(w, self._p_w), w)
            sets = dict(sets)
            sets["pteach"] = pm
'''
NEW = '''                w = torch.where(pm, torch.full_like(w, self._p_w), w)
            m36w = os.environ.get("XT_M36_ROUGH_W", "")
            if m36w and "m35_mild" in m35_sets:
                v36 = [float(v) for v in m36w.split(",")]
                cx36 = v36[1] if len(v36) > 1 else 3.0
                sel36 = m35_sets["m35_mild"]
                if os.environ.get("XT_M36_REL", "") and "xt_m35" in obs.keys():   # released tiles only (bit 4)
                    sel36 = (obs["xt_m35"].reshape(-1).round().long() & 4) > 0
                r36 = pm & sel36 & (a[:, 3 * (hh - 1)] > cx36)
                w = torch.where(r36, w * v36[0], w)
                m35_sets["m36_rough"] = r36
            sets = dict(sets)
            sets["pteach"] = pm
            if "m36_rough" in m35_sets:
                sets["m36_rough"] = m35_sets["m36_rough"]
'''
assert s.count(OLD) == 1, ("bc anchor", s.count(OLD))
s = s.replace(OLD, NEW)
# m35_sets is defined only inside the e_flat branch; make sure it exists before use
OLD2 = '''        if self._p_path:                             # P1: posture teacher labels on the sprint-command rows
'''
NEW2 = '''        m35_sets = {}
        if self._p_path:                             # P1: posture teacher labels on the sprint-command rows
'''
assert s.count(OLD2) == 1, ("bc anchor 2", s.count(OLD2))
s = s.replace(OLD2, NEW2)
open(bc_dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched", bc_dst)

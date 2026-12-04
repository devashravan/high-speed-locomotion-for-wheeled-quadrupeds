"""Add the env-gated gear-3 takeover hook (XT_G3=<json>) to eval_obj4.py and eval_obj4_sub.py (4 Dec). With XT_G3 unset
nothing changes. Backups *.pre_g3. Usage: python patch_g3.py <scripts dir>"""
import os, shutil, sys
d = sys.argv[1]
old = ('        _trot = TrotTakeover(model, drv.POLICY_JOINT_NAMES)\n')
new = (old +
       '    if os.environ.get("XT_G3"):              # 4 Dec gear-3 rig: scripted pattern takeover (g3_takeover.py)\n'
       '        from g3_takeover import G3Takeover\n'
       '        _trot = G3Takeover(model, drv.POLICY_JOINT_NAMES)\n')
for f in ("eval_obj4.py", "eval_obj4_sub.py"):
    p = os.path.join(d, f)
    s = open(p, encoding="utf-8").read()
    if "XT_G3" in s:
        print(f, "already patched"); continue
    assert s.count(old) == 1, (f, s.count(old))
    shutil.copy(p, p + ".pre_g3")
    open(p, "w", encoding="utf-8", newline="\n").write(s.replace(old, new))
    print(f, "patched")

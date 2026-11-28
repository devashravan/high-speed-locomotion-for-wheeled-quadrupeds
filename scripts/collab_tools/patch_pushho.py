"""Objective B step 1b: add a PUSH-triggered handover to the evaluator (idempotent; evaluator behaviour is unchanged
unless --handover-push-window > 0).

  --handover-policy <jit> --handover-push-window T --handover-blend-s b
      the second policy drives for T seconds from each push onset, with a linear fade of b seconds at entry and at
      return (both inside the window); weight 0 everywhere else. Its observation history is kept warm on every tick
      (it sees the EXECUTED actions as last_action), as in the existing launch handover.
  A sham handover = the same with --push-force 0.001 (a push too small to matter; the 'pushing' flag still marks it).

Usage: patch_pushho.py <path to eval_scenario_dhav1w.py>"""
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
if "handover-push-window" in s:
    print("already patched"); sys.exit(0)


def rep(old, new):
    global s
    assert s.count(old) == 1, f"anchor not unique / missing: {old[:60]!r} x{s.count(old)}"
    s = s.replace(old, new)


rep("    next_push, push_left, push_vec = 0, 0, np.zeros(3)\n",
    "    next_push, push_left, push_vec = 0, 0, np.zeros(3)\n"
    "    last_push_tp = None               # profile time of the latest push onset (push-triggered handover)\n")
rep("                    next_push += 1\n",
    "                    next_push += 1\n"
    "                    last_push_tp = tp\n")
rep('                w2 = 0.0 if tp < 0 else float(np.clip((ho["end"] - tp) / max(ho["blend"], 1e-6), 0.0, 1.0))\n',
    '                if ho.get("push_win", 0.0) > 0:      # push-triggered window, faded at entry and return\n'
    '                    if last_push_tp is None:\n'
    '                        w2 = 0.0\n'
    '                    else:\n'
    '                        u_, T_, b_ = tp - last_push_tp, ho["push_win"], ho["blend"]\n'
    '                        if u_ < 0 or u_ >= T_:\n'
    '                            w2 = 0.0\n'
    '                        elif b_ <= 1e-6:\n'
    '                            w2 = 1.0\n'
    '                        else:\n'
    '                            w2 = float(np.clip(min(u_ + rt.policy_dt, T_ - u_) / b_, 0.0, 1.0))\n'
    '                else:\n'
    '                    w2 = 0.0 if tp < 0 else float(np.clip((ho["end"] - tp) / max(ho["blend"], 1e-6), 0.0, 1.0))\n')
rep('    ap.add_argument("--handover-legs-only", action="store_true"',
    '    ap.add_argument("--handover-push-window", type=float, default=0.0,\n'
    '                    help="If > 0: the handover policy drives for this many seconds after each push onset instead of "\n'
    '                         "at launch; --handover-blend-s is then the fade at entry and at return.")\n'
    '    ap.add_argument("--handover-legs-only", action="store_true"')
rep('                    "legs_only": bool(args.handover_legs_only)}\n',
    '                    "legs_only": bool(args.handover_legs_only),\n'
    '                    "push_win": float(args.handover_push_window)}\n')
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched", p)

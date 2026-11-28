"""One-off (26 Nov, ChatGPT Round 99): a21_eval.py fixed-command sweep mode (XT_A21_FIX) + stance median, landing p99,
mean vy. Idempotent."""
p = r"D:\inter iit\collab\tools\a21_eval.py"
s = open(p, encoding="utf-8").read()
if "XT_A21_FIX" in s:
    raise SystemExit("already patched")
old = 'JOBS = [("dash", s, n) for s in (1, 3) for n in range(5)] + [("fix", v, n) for v in (4, 5, 6) for n in range(2)]\n'
assert old in s
s = s.replace(old, old + 'if os.environ.get("XT_A21_FIX"):                 # Round 99 sweep: fixed commands only, 2 noise seeds\n'
              '    JOBS = [("fix", float(v), n) for v in os.environ["XT_A21_FIX"].split(",") for n in range(2)]\n')
old2 = '               flight=float(np.mean(air)), flight_p95'
assert old2 in s
s = s.replace(old2, '               stance_med=1000 * float(np.nanmedian(_stance_runs(loaded, dt))),\n'
              '               land_p99=float(np.percentile(fup.sum(1) / mg, 99)),\n'
              '               vy_mean=float(np.mean(z["vy"][mv])) if "vy" in z else np.nan,\n' + old2)
old3 = 'def agg(rows, key):'
s = s.replace(old3, 'def _stance_runs(loaded, dt):\n    out = []\n    for j in range(loaded.shape[1]):\n        c = 0\n'
              '        for a_ in loaded[:, j]:\n            if a_:\n                c += 1\n            elif c:\n'
              '                out.append(c * dt)\n                c = 0\n    return np.array(out or [np.nan])\n\n\n' + old3)
s = s.replace('"fa_med", "fa_p95", "flight", "flight_p95"',
              '"fa_med", "fa_p95", "stance_med", "land_p99", "vy_mean", "flight", "flight_p95"')
open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")

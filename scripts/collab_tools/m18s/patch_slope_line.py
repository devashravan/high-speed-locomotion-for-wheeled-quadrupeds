"""m18u (3 Dec, option 1): the slope cohort's climbing rows get a heading-hold yaw command every step, like the
evaluator's heading hold (gain 2, cap 1 rad/s) toward the heading they had when the climbing command was set.
XT_D2_SLOPE_LINE=1 turns it on (default 0 = off)."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8").read()
reps = [
    ('D2_SLOPE_WHEAD = float(os.environ.get("XT_D2_SLOPE_WHEAD", 0.0))\n',
     'D2_SLOPE_WHEAD = float(os.environ.get("XT_D2_SLOPE_WHEAD", 0.0))\n'
     'D2_SLOPE_LINE = os.environ.get("XT_D2_SLOPE_LINE", "0") == "1"\n'),
    ('''                    ob = self._env.__dict__.get("_xt_d2_obs")           # m17: the hard-tile top cohort holds its line
''',
     '''                    sh = self._env.__dict__.get("_xt_d2_slope_hd")      # m18u: climbing rows get a heading hold
                    if sh is not None and D2_SLOPE_LINE:
                        isl = sh["on"].nonzero(as_tuple=False).flatten()
                        if isl.numel():
                            hd = self.robot.data.heading_w[isl].to(sh["yaw"].dtype)
                            err = torch.remainder(sh["yaw"][isl] - hd + torch.pi, 2 * torch.pi) - torch.pi
                            self.vel_command_b[isl, 2] = (2.0 * err).clamp(-1.0, 1.0).to(self.vel_command_b.dtype)
                    ob = self._env.__dict__.get("_xt_d2_obs")           # m17: the hard-tile top cohort holds its line
'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
open(dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched ->", dst)

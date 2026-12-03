"""m18t (3 Dec): keep-heading cost on climbing rows. Off by default.
  XT_D2_SLOPE_WHEAD  weight of -min(|heading - heading when the climbing command was set|, 1 rad) on the slope cohort's
                     climbing rows (0 = off). The climbing command is straight (yaw 0), so holding the start heading is
                     what the slope test asks; the policy is blind, so the cost teaches it to resist being turned."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8").read()
reps = [
    ('D2_SLOPE_NAME = "d2_slope"\n',
     'D2_SLOPE_NAME = "d2_slope"\n'
     'D2_SLOPE_WHEAD = float(os.environ.get("XT_D2_SLOPE_WHEAD", 0.0))\n'),
    ('''                        isl = env_ids[pk]
                        nsl = isl.numel()
''',
     '''                        isl = env_ids[pk]
                        nsl = isl.numel()
                        sh = e.__dict__.get("_xt_d2_slope_hd")          # m18t: climbing rows and their start heading
                        if sh is None:
                            sh = e._xt_d2_slope_hd = {"on": torch.zeros(e.num_envs, dtype=torch.bool, device=e.device),
                                                      "yaw": torch.zeros(e.num_envs, device=e.device)}
                        sh["on"][env_ids] = False
                        if nsl:
                            sh["on"][isl] = True
                            sh["yaw"][isl] = self.robot.data.heading_w[isl].to(sh["yaw"].dtype)
'''),
    ('''        cfg.curriculum["d2_slope_stats"] = CurriculumTermCfg(func=_d2_slope_stats)
''',
     '''        cfg.curriculum["d2_slope_stats"] = CurriculumTermCfg(func=_d2_slope_stats)
        if D2_SLOPE_WHEAD > 0.0:
            cfg.rewards["d2_slope_head"] = RewardTermCfg(func=_d2_slope_head, weight=-D2_SLOPE_WHEAD)
'''),
    ('''def _d2_slope_stats(env, env_ids):''',
     '''def _d2_slope_head(env):
    """m18t: |heading error| (rad, capped at 1) of the slope cohort's climbing rows against their start heading."""
    sh = env.__dict__.get("_xt_d2_slope_hd")
    if sh is None:
        return torch.zeros(env.num_envs, device=env.device)
    err = torch.remainder(env.scene["robot"].data.heading_w - sh["yaw"] + torch.pi, 2 * torch.pi) - torch.pi
    return sh["on"].float() * err.abs().clamp(max=1.0)


def _d2_slope_stats(env, env_ids):'''),
    ('''            out["slope_level"] = float(env.scene.terrain.terrain_levels[on].float().mean())
''',
     '''            out["slope_level"] = float(env.scene.terrain.terrain_levels[on].float().mean())
            sh = env.__dict__.get("_xt_d2_slope_hd")
            if sh is not None and bool(sh["on"].any()):
                err = torch.remainder(d.heading_w - sh["yaw"] + torch.pi, 2 * torch.pi) - torch.pi
                out["slope_head_err_deg"] = float(torch.rad2deg(err[sh["on"]].abs()).mean())
                out["slope_climb_rows_frac"] = float(sh["on"].float().mean())
'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
open(dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched ->", dst)

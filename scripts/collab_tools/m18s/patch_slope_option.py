"""m18s (3 Dec): add the slope option to the ObjD2 task. Every item is off at its default, so earlier stages are
unchanged.
  XT_D2_SLOPE        proportion of a new terrain column "d2_slope" (inverted pyramid: spawn on the bottom platform,
                     every direction goes uphill), appended LAST so the existing column ids keep their meaning
  XT_D2_SLOPE_RANGE  slope (rise / run) from difficulty 0 to 1, default 0.05,0.47 (~3 to 25 deg)
  XT_D2_SLOPE_TOP    share of the cohort rows on that column given a straight climbing command, default 1.0
  XT_D2_SLOPE_VX     climbing command range, default 3.0,7.0 (m/s)
Usage: python patch_slope_option.py <in.py> <out.py>"""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8").read()

A = 'D2_MIX = tuple(float(v) for v in os.environ.get("XT_D2_MIX", "0.15,0.15,0.10,0.20,0.25,0.15").split(","))\n'
B = ('# m18s (3 Dec): slope climbing. XT_D2_SLOPE = proportion of a new inverted-pyramid column "d2_slope" (appended last);\n'
     '# XT_D2_SLOPE_TOP = share of its unloaded cohort rows given (U(XT_D2_SLOPE_VX), 0, 0). Default 0 = off.\n'
     'D2_SLOPE = float(os.environ.get("XT_D2_SLOPE", 0.0))\n'
     'D2_SLOPE_RANGE = tuple(float(v) for v in os.environ.get("XT_D2_SLOPE_RANGE", "0.05,0.47").split(","))\n'
     'D2_SLOPE_TOP = float(os.environ.get("XT_D2_SLOPE_TOP", 1.0))\n'
     'D2_SLOPE_VX = tuple(float(v) for v in os.environ.get("XT_D2_SLOPE_VX", "3.0,7.0").split(","))\n'
     'D2_SLOPE_NAME = "d2_slope"\n'
     'assert 0.0 <= D2_SLOPE < 1.0 and 0.0 <= D2_SLOPE_TOP <= 1.0 and len(D2_SLOPE_VX) == 2 and len(D2_SLOPE_RANGE) == 2, \\\n'
     '    (D2_SLOPE, D2_SLOPE_TOP, D2_SLOPE_VX, D2_SLOPE_RANGE)\n')
assert s.count(A) == 1
s = s.replace(A, B + A)

C = '                        base = base & ~pick\n                    free = base & (col[env_ids] == self.flat_col)\n'
D = ('                        base = base & ~pick\n'
     '                    if D2_SLOPE > 0.0 and D2_SLOPE_NAME in self.cfg.dash_terrains:   # m18s: climbing command on slopes\n'
     '                        sc = self.cfg.dash_terrains.index(D2_SLOPE_NAME)\n'
     '                        pk = base & (col[env_ids] == sc) & (torch.rand(env_ids.numel(), device=self.device) < D2_SLOPE_TOP)\n'
     '                        ld1 = getattr(e, "_xt_loaded", None)\n'
     '                        if ld1 is not None:\n'
     '                            pk &= ~ld1[env_ids]\n'
     '                        isl = env_ids[pk]\n'
     '                        nsl = isl.numel()\n'
     '                        if nsl:\n'
     '                            vs = D2_SLOPE_VX[0] + (D2_SLOPE_VX[1] - D2_SLOPE_VX[0]) * torch.rand(nsl, device=self.device)\n'
     '                            self.vel_command_b[isl, 0] = vs.to(self.vel_command_b.dtype)\n'
     '                            self.vel_command_b[isl, 1] = 0.0\n'
     '                            self.vel_command_b[isl, 2] = 0.0\n'
     '                            self.vel_command_w[isl] = self.vel_command_b[isl]\n'
     '                            self.is_heading_env[isl] = False\n'
     '                            self.is_world_env[isl] = False\n'
     '                            for flag in ("is_atcap_env", "is_sprint_env"):\n'
     '                                f = getattr(self, flag, None)\n'
     '                                if f is not None:\n'
     '                                    f[isl] = False\n'
     '                            st1 = getattr(e, "_xt_a20a_stand", None)\n'
     '                            if st1 is not None:\n'
     '                                st1[isl] = 0.0\n'
     '                            self.time_left[isl] = D2_HOLD[0] + torch.rand(nsl, device=self.device) * (D2_HOLD[1] - D2_HOLD[0])\n'
     '                            kind[isl] = 4\n'
     '                            self._d2_set[isl] = self.vel_command_b[isl, :3].float()\n'
     '                        cs = e.__dict__.setdefault("_xt_d2_slope_n", torch.zeros(3, device=e.device))\n'
     '                        cs += torch.tensor([float(env_ids.numel()), float((base & (col[env_ids] == sc)).sum()), float(nsl)], device=e.device)\n'
     '                        base = base & ~pk\n'
     '                    free = base & (col[env_ids] == self.flat_col)\n')
assert s.count(C) == 1, "routing anchor"
s = s.replace(C, D)

E = '    cfg.curriculum["d2_stats"] = CurriculumTermCfg(func=_d2_stats)\n    return cfg\n\n\ndef arm21d2_runner_cfg():'
F = ('    cfg.curriculum["d2_stats"] = CurriculumTermCfg(func=_d2_stats)\n'
     '    if D2_SLOPE > 0.0:                                                    # m18s: slope column, appended last\n'
     '        from mjlab.terrains.heightfield_terrains import HfPyramidSlopedTerrainCfg\n'
     '        gen = cfg.scene.terrain.terrain_generator\n'
     '        ref = gen.sub_terrains["flat"]\n'
     '        gen.sub_terrains[D2_SLOPE_NAME] = HfPyramidSlopedTerrainCfg(\n'
     '            proportion=D2_SLOPE / max(1e-9, 1.0 - D2_SLOPE) * sum(float(v.proportion) for v in gen.sub_terrains.values()),\n'
     '            size=ref.size, slope_range=D2_SLOPE_RANGE, platform_width=2.0, border_width=0.25, inverted=True)\n'
     '        gen.num_cols = len(gen.sub_terrains)\n'
     '        tw2 = cfg.commands["twist"]\n'
     '        tw2.dash_terrains = tuple(gen.sub_terrains)\n'
     '        tw2.dash_frac_by_terrain = {**tw2.dash_frac_by_terrain, D2_SLOPE_NAME: 0.0}\n'
     '        cfg.curriculum["d2_slope_stats"] = CurriculumTermCfg(func=_d2_slope_stats)\n'
     '    return cfg\n\n\n'
     'def _d2_slope_stats(env, env_ids):\n'
     '    """m18s: how many reset rows landed on the slope column and got a climbing command; mean forward speed and\n'
     '    pitch of the robots on that column now (signed nose-up incline from projected gravity)."""\n'
     '    out = {}\n'
     '    cs = env.__dict__.get("_xt_d2_slope_n")\n'
     '    if cs is not None and float(cs[0]) > 0:\n'
     '        out["slope_rows_of_resets"] = float(cs[1] / cs[0])\n'
     '        out["slope_climb_of_resets"] = float(cs[2] / cs[0])\n'
     '    names = tuple(env.cfg.scene.terrain.terrain_generator.sub_terrains)\n'
     '    if D2_SLOPE_NAME in names:\n'
     '        on = env.scene.terrain.terrain_types == names.index(D2_SLOPE_NAME)\n'
     '        if bool(on.any()):\n'
     '            d = env.scene["robot"].data\n'
     '            out["slope_envs_frac"] = float(on.float().mean())\n'
     '            out["slope_vx"] = float(d.root_link_lin_vel_b[on, 0].mean())\n'
     '            out["slope_incline"] = float((-d.projected_gravity_b[on, 0]).mean())\n'
     '            out["slope_level"] = float(env.scene.terrain.terrain_levels[on].float().mean())\n'
     '    return out\n\n\n'
     'def arm21d2_runner_cfg():')
assert s.count(E) == 1, "cfg anchor"
s = s.replace(E, F)
open(dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched ->", dst)

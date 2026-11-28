

# ---------------------------------------------------------------------------------------------------------------------
# W4-Y (26 Nov, ChatGPT Rounds 92-93 Route B): stepping-turn distillation. Teacher = frozen W3B-587 actor + the scripted
# trot-in-place layer of collab/tools/turn_teacher.py (batched, same maths). Under the pure-yaw gate
# G = clip((0.15 - |v_cmd|) / 0.10) clip((|wz| - 0.15) / 0.15) (newest command frame, cols 15-17):
#   W3B sees every command frame scaled by (1 - G + G wc); with G > 0.5 its vx / vy command frames are replaced by
#   -kv * (0.2 s EMA of its own velocity estimate) (drift feedback through its own tracking), and joint offsets are added:
#   diagonal trot (FL+RR, FR+RL) with period T, lift dz = h sin(pi s) in swing, yaw sweep psi of each foot around the
#   trunk centre (swing -D/2 -> +D/2 cosine, stance +D/2 -> -D/2 linear, D = k wz T (1 - sw/2)), stance balance
#   dz = clip(-kb 0.35 (y gy / 0.1976 + x gx / 0.27), +-0.03); foot offsets -> joints by hip dy / 0.35 and the planar
#   thigh / calf Jacobian at the default pose; amplitude ramps in over 0.4 s; wheels x (1 - G wd).
# Everywhere else the label is W3B itself. Labels recorded at act time (per-robot clock); DAgger beta schedule as W3A.
# Loss = 2 x mean over non-yaw samples + 1 x mean over yaw samples (ChatGPT Round 93: protect W3B first).
# Env vars: XT_W3A_TEACHER (W3B checkpoint), XT_ST = "T,sw,h,k,kb,wd,wc,kv", XT_W2A_BETA / _LR / _EPOCHS / _MB.

ST_XN = (0.229, 0.229, -0.308, -0.308)
ST_YN = (0.1976, -0.1976, 0.1976, -0.1976)
ST_OFF = (0.0, 0.5, 0.5, 0.0)


def _st_jinv(t1, t2):
    s1, c1, s12, c12 = math.sin(t1), math.cos(t1), math.sin(t1 + t2), math.cos(t1 + t2)
    x = -L1 * s1 - L2 * s12
    z = -L1 * c1 - L2 * c12
    a, b, c, d = z, -L2 * c12, -x, L2 * s12
    det = a * d - b * c
    return (d / det, -b / det, -c / det, a / det)


ST_JI = tuple(_st_jinv(t1, t2) for t1, t2 in LEG_DEF)


class StepTurnBCPPO(PostureBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        (self._st_T, self._st_sw, self._st_h, self._st_k, self._st_kb, self._st_wd, self._st_wc,
         self._st_kv) = (float(v) for v in os.environ["XT_ST"].split(","))
        self._st_phi = self._st_amp = self._st_vf = None

    def _posture_labels(self, obs):
        a = obs["actor"]
        n, dev = a.shape[0], a.device
        if self._st_phi is None:
            self._st_phi = torch.zeros(n, device=dev)
            self._st_amp = torch.zeros(n, device=dev)
            self._st_vf = torch.zeros(n, 2, device=dev)
        c = a[:, 15:18]
        v = c[:, :2].norm(dim=1)
        g = ((0.15 - v) / 0.10).clamp(0.0, 1.0) * ((c[:, 2].abs() - 0.15) / 0.15).clamp(0.0, 1.0)
        on = g > 0.5
        with torch.no_grad():
            vh = self._w2a_teacher.estimate(a)[:, :2]
            self._st_vf = torch.where(on[:, None], self._st_vf + 0.0952 * (vh - self._st_vf), torch.zeros_like(vh))
            a2 = a.clone()
            a2[:, 0:18] = a[:, 0:18] * (1.0 - g + g * self._st_wc)[:, None]
            if self._st_kv > 0.0:
                for f in range(a.shape[-1] // ONE_STEP_WIDTH):
                    a2[:, 3 * f] = torch.where(on, -self._st_kv * self._st_vf[:, 0], a2[:, 3 * f])
                    a2[:, 3 * f + 1] = torch.where(on, -self._st_kv * self._st_vf[:, 1], a2[:, 3 * f + 1])
            o2 = obs.clone()
            o2["actor"] = a2
            self._w2a_teacher(o2, stochastic_output=True)
            mu, sd = self._w2a_teacher.output_distribution_params[:2]
            mu = mu.detach().clone()
        dt = 0.02
        self._st_phi = torch.where(on, torch.remainder(self._st_phi + dt / self._st_T, 1.0), torch.zeros_like(g))
        self._st_amp = torch.where(on, (self._st_amp + dt / 0.4).clamp(0.0, 1.0), torch.zeros_like(g))
        half = self._st_sw * 0.5
        wz = c[:, 2]
        D = self._st_k * wz * self._st_T * (1.0 - half)
        gx, gy = a[:, 51], a[:, 52]
        lab = mu.clone()
        am = self._st_amp
        gg = g * on.float()
        for k in range(4):
            u = torch.remainder(self._st_phi + ST_OFF[k], 1.0)
            swing = u < half
            s = (u / half).clamp(0.0, 1.0)
            r = ((u - half) / (1.0 - half)).clamp(0.0, 1.0)
            psi = torch.where(swing, -0.5 * D + D * (1.0 - torch.cos(math.pi * s)) * 0.5, 0.5 * D - D * r)
            lean = ST_YN[k] * gy / 0.1976 + ST_XN[k] * gx / 0.27
            dz = torch.where(swing, self._st_h * torch.sin(math.pi * s),
                             (-self._st_kb * 0.35 * lean).clamp(-0.03, 0.03))
            dz = dz * am
            dxf = -psi * ST_YN[k] * am
            dyf = psi * ST_XN[k] * am
            ji = ST_JI[k]
            dt1 = ji[0] * dxf + ji[1] * dz
            dt2 = ji[2] * dxf + ji[3] * dz
            lab[:, 4 * k] = mu[:, 4 * k] + gg * (dyf / 0.35) / HIP_SCALE
            lab[:, 4 * k + 1] = mu[:, 4 * k + 1] + gg * dt1 / TC_SCALE
            lab[:, 4 * k + 2] = mu[:, 4 * k + 2] + gg * dt2 / TC_SCALE
            lab[:, 4 * k + 3] = mu[:, 4 * k + 3] * (1.0 - gg * self._st_wd)
        self._last_launch_g = torch.zeros_like(g)
        return lab, sd, on.float()

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        super().process_env_step(obs, rewards, dones, extras)
        if self._st_phi is not None:
            d = dones.to(self._st_phi.device).bool().view(-1)
            self._st_phi[d] = 0.0
            self._st_amp[d] = 0.0
            self._st_vf[d] = 0.0

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        lab_all = self._lab.flatten(0, 1)
        yaw_all = self._p_active.flatten(0, 1) > 0.5
        m = obs_all.batch_size[0]
        out = {"st_beta": self._beta(), "st_teacher_env_frac": float(self._w2a_mask.float().mean()),
               "st_yaw_frac": float(yaw_all.float().mean())}
        tot = ty = tp = 0.0
        n = 0
        for _ in range(self._w2a_epochs):
            for chunk in torch.randperm(m, device=self.device).split(self._w2a_mb):
                self.actor(obs_all[chunk], stochastic_output=True)
                err = (self.actor.output_distribution_params[0] - lab_all[chunk]).square().mean(-1)
                yw = yaw_all[chunk].float()
                ly = (err * yw).sum() / yw.sum().clamp_min(1.0)
                lp = (err * (1.0 - yw)).sum() / (1.0 - yw).sum().clamp_min(1.0)
                loss = 2.0 * lp + 1.0 * ly
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._raw_actor.mlp.parameters(), self.max_grad_norm)
                self._w2a_opt.step()
                tot += float(loss.detach())
                ty += float(ly.detach())
                tp += float(lp.detach())
                n += 1
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        out.update({"st_bc": tot / max(n, 1), "st_bc_yaw": ty / max(n, 1), "st_bc_protected": tp / max(n, 1)})
        return out

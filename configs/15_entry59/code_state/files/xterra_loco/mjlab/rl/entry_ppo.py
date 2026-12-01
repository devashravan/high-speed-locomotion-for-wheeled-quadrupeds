"""PPO with a small supervised actor step on a verified standing-to-trot trajectory."""

from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from .estimator import EstimatorPPO


class EntryPPO(EstimatorPPO):
    """Constrain each imitation update by measuring its effect on current rollout actions."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        path = Path(__file__).resolve().parents[1] / "tasks/velocity/config/dhav1w/entry_demo.npz"
        with np.load(path) as data:
            self.demo_obs = torch.as_tensor(data["obs"], device=self.device)
            self.demo_actions = torch.as_tensor(data["actions"], device=self.device)
            self.handover = int(data["handover"])
        self.imitation_updates = 0

    def update(self):
        actor = self._raw_actor
        group, = actor.obs_groups
        live_obs = self.storage.observations[group].flatten(0, 1)
        ix = torch.randint(len(live_obs), (256,), device=self.device)
        anchor = TensorDict({group: live_obs[ix].clone()}, batch_size=[len(ix)])
        metrics = super().update()
        self.imitation_updates += 1
        fade = max(0., 1. - (self.imitation_updates - 1) / 400.)
        if fade == 0.:
            return metrics
        # Keep short launch and handover segments represented alongside steady running.
        h = self.handover
        ix = torch.cat([torch.randint(lo, hi, (n,), device=self.device)
                        for lo, hi, n in ((0, h, 32), (h - 10, h + 25, 32),
                                          (h, len(self.demo_obs), 64))])
        demo = TensorDict({group: self.demo_obs[ix]}, batch_size=[len(ix)])
        target = self.demo_actions[ix]
        with torch.no_grad():
            before = actor(anchor)
        loss = torch.nn.functional.smooth_l1_loss(actor(demo), target)
        params = tuple(actor.mlp.parameters())
        grad = torch.autograd.grad(loss, params)
        if self.is_multi_gpu:
            for g in grad:
                torch.distributed.all_reduce(g)
                g.div_(self.gpu_world_size)
        norm = torch.stack([g.square().sum() for g in grad]).sum().sqrt().clamp_min(1e-8)
        accepted, drift = 0., 0.
        with torch.no_grad():
            original = [p.clone() for p in params]
            for attempt in range(6):
                step = .05 * fade / (2 ** attempt)
                for p, old, g in zip(params, original, grad, strict=True):
                    p.copy_(old - (step / norm) * g)
                # Limit the 95th percentile of per-observation action RMS. A rare
                # state outside the anchor sample can still regress; evaluate it.
                drift = (actor(anchor) - before).square().mean(1).sqrt().quantile(.95)
                improvement = loss.detach() - torch.nn.functional.smooth_l1_loss(actor(demo), target)
                if self.is_multi_gpu:
                    torch.distributed.all_reduce(drift, op=torch.distributed.ReduceOp.MAX)
                    torch.distributed.all_reduce(improvement, op=torch.distributed.ReduceOp.MIN)
                if drift.item() <= .02 and improvement.item() > 0:
                    accepted = step
                    break
            if not accepted:
                for p, old in zip(params, original, strict=True):
                    p.copy_(old)
                drift = 0.
        metrics.update({"entry/demo_huber": loss.item(), "entry/step_size": accepted,
                        "entry/live_action_rms_p95": float(drift)})
        return metrics

    def save(self):
        return {**super().save(), "entry_imitation_updates": self.imitation_updates}

    def load(self, loaded_dict, load_cfg, strict=True):
        resume = super().load(loaded_dict, load_cfg, strict)
        self.imitation_updates = int(loaded_dict.get("entry_imitation_updates", 0)) if resume else 0
        return resume

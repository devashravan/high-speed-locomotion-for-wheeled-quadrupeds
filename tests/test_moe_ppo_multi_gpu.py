"""Multi-GPU sync of MoePPO's supervised heads (velocity and gait-phase
estimators, each with its own Adam outside the PPO step): moe_ppo.all_reduce_grads.
Two CPU processes on the gloo backend stand in for two GPUs."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from xterra_loco.mjlab.rl.moe_ppo import all_reduce_grads

WORLD = 2


def _worker(rank: int, init_file: str, out: dict) -> None:
    dist.init_process_group("gloo", init_method=f"file:///{init_file}", rank=rank, world_size=WORLD)
    try:
        torch.manual_seed(0)  # same start weights on both ranks, as after broadcast_parameters
        head = nn.Sequential(nn.Linear(4, 8), nn.ELU(), nn.Linear(8, 2))
        unused = nn.Parameter(torch.zeros(3))  # no grad: skipped on every rank
        opt = torch.optim.Adam(head.parameters(), lr=1e-2)
        g = torch.Generator().manual_seed(100 + rank)  # each rank sees its own rollout
        for _ in range(5):
            x, y = torch.randn(32, 4, generator=g), torch.randn(32, 2, generator=g)
            loss = (head(x) - y).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            local = [p.grad.clone() for p in head.parameters()]
            all_reduce_grads([*head.parameters(), unused], WORLD)
            gathered = [[torch.empty_like(t) for _ in range(WORLD)] for t in local]
            for t, bucket in zip(local, gathered):
                dist.all_gather(bucket, t)
            for p, bucket in zip(head.parameters(), gathered):
                assert torch.allclose(p.grad, sum(bucket) / WORLD, atol=1e-6)
            assert unused.grad is None
            opt.step()
        out[rank] = torch.cat([p.detach().view(-1) for p in head.parameters()])
    finally:
        dist.destroy_process_group()


def test_supervised_heads_stay_identical_across_ranks(tmp_path):
    out = mp.Manager().dict()
    init_file = (tmp_path / "pg").as_posix()
    mp.spawn(_worker, args=(init_file, out), nprocs=WORLD, join=True)
    assert torch.equal(out[0], out[1])

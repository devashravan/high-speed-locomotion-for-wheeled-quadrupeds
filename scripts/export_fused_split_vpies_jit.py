"""Export a stage 2 split-head VPIES checkpoint as a fused TorchScript policy.

Same function as the run's ``model_<N>_jit.pt`` (``_JitSplitVpiesActor``),
with fewer layer calls and frozen: every leg / wheel pair (short encoders, long-encoder
frame MLPs, convs and projections, velocity estimators, heads) becomes one
layer with block-diagonal weights, and the heads' last layer also does the
scatter into the 16 action columns. At batch 1 run time is set by the
number of calls, not the arithmetic. The input (flat term-major actor vector,
as deploy.yaml describes it) and the 16 raw actions are unchanged.

Usage:
    python scripts/export_fused_split_vpies_jit.py <run_dir>/model_<N>.pt

Reads ``<run_dir>/params/agent.yaml`` for the actor settings, writes
``<run_dir>/model_<N>_fused_jit.pt``, and checks it against
``<run_dir>/model_<N>_jit.pt`` (or a fresh unfused export) on random inputs.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from tensordict import TensorDict

from xterra_loco.mjlab.rl.split_vpies import SplitVpiesActor, soft_limit
from xterra_loco.mjlab.rl.vpies import CausalConv1d, LongEncoder
from xterra_loco.mjlab.rl.wheel_ff_vpies import wheel_ff_actions

NUM_ACTIONS = 16


# ----------------------------------------------------------------- fusing
def _block_linear(a: nn.Linear, b: nn.Linear) -> nn.Linear:
    out = nn.Linear(a.in_features + b.in_features, a.out_features + b.out_features)
    with torch.no_grad():
        out.weight.zero_()
        out.weight[: a.out_features, : a.in_features] = a.weight
        out.weight[a.out_features :, a.in_features :] = b.weight
        out.bias.copy_(torch.cat([a.bias, b.bias]))
    return out


def _fuse_mlp(a: nn.Sequential, b: nn.Sequential) -> nn.Sequential:
    """Two MLPs of equal depth and activations -> one block-diagonal MLP on cat(x_a, x_b)."""
    la, lb = list(a), list(b)
    if len(la) != len(lb):
        raise ValueError(f"MLPs differ in depth: {len(la)} vs {len(lb)}")
    layers: list[nn.Module] = []
    for ma, mb in zip(la, lb):
        if isinstance(ma, nn.Linear) and isinstance(mb, nn.Linear):
            layers.append(_block_linear(ma, mb))
        elif type(ma) is type(mb) and not any(True for _ in ma.parameters()):
            layers.append(copy.deepcopy(ma))
        else:
            raise ValueError(f"cannot fuse {type(ma).__name__} with {type(mb).__name__}")
    return nn.Sequential(*layers)


def _fuse_conv(a: CausalConv1d, b: CausalConv1d) -> nn.Conv1d:
    ca, cb = a.conv, b.conv
    if (ca.kernel_size, ca.stride, a.pad) != (cb.kernel_size, cb.stride, b.pad):
        raise ValueError("convs differ in kernel / stride")
    if ca.in_channels == cb.in_channels and ca.out_channels == cb.out_channels:
        out = nn.Conv1d(2 * ca.in_channels, 2 * ca.out_channels, ca.kernel_size[0], ca.stride[0], groups=2)
        with torch.no_grad():
            out.weight.copy_(torch.cat([ca.weight, cb.weight], dim=0))
            out.bias.copy_(torch.cat([ca.bias, cb.bias]))
        return out
    out = nn.Conv1d(ca.in_channels + cb.in_channels, ca.out_channels + cb.out_channels, ca.kernel_size[0], ca.stride[0])
    with torch.no_grad():
        out.weight.zero_()
        out.weight[: ca.out_channels, : ca.in_channels] = ca.weight
        out.weight[ca.out_channels :, ca.in_channels :] = cb.weight
        out.bias.copy_(torch.cat([ca.bias, cb.bias]))
    return out


class _FusedLongEncoder(nn.Module):
    """Leg + wheel long encoders on cat(leg_seq, wheel_seq) per frame -> cat(hl, wl)."""

    def __init__(self, a: LongEncoder, b: LongEncoder) -> None:
        super().__init__()
        if a.out_len != b.out_len or len(a.convs) != len(b.convs):
            raise ValueError("long encoders differ in time length or conv depth")
        self.frame_mlp = _fuse_mlp(a.frame_mlp, b.frame_mlp)
        self.convs = nn.ModuleList(_fuse_conv(ca, cb) for ca, cb in zip(a.convs, b.convs))
        self.pads = [int(c.pad) for c in a.convs]
        self.act = copy.deepcopy(a.act)
        # Flatten is channel-major, so cat(leg C, wheel C) flattens to cat(leg, wheel).
        self.proj = _block_linear(a.proj, b.proj)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        x = self.frame_mlp(seq).transpose(1, 2)
        for i, conv in enumerate(self.convs):
            x = self.act(conv(nn.functional.pad(x, (self.pads[i], 0))))
        return self.proj(x.flatten(1))


class FusedSplitVpiesPolicy(nn.Module):
    """Deployment policy, fused. Input (B, Wl*F) flat term-major; output 16 raw actions."""

    def __init__(self, m: SplitVpiesActor) -> None:
        super().__init__()
        if m.wheels_locked:
            raise ValueError("stage 1 checkpoint (wheels locked): nothing to fuse, use the run's _jit.pt")
        self.obs_normalizer = copy.deepcopy(m.obs_normalizer)
        self.short = _fuse_mlp(m.leg_short_encoder, m.short_encoder)
        self.long = _FusedLongEncoder(m.leg_long_encoder, m.long_encoder)
        self.est = _fuse_mlp(m.leg_velocity_estimator, m.velocity_estimator)
        head = _fuse_mlp(m.leg_mlp, m.wheel_mlp)
        # Last layer: fold the scatter into the 16 action columns.
        last = head[-1]
        scatter = torch.cat([m.leg_scatter, m.wheel_scatter], dim=0)  # (12 + 4, 16)
        folded = nn.Linear(last.in_features, NUM_ACTIONS)
        with torch.no_grad():
            folded.weight.copy_(scatter.t() @ last.weight)
            folded.bias.copy_(last.bias @ scatter)
        self.head = nn.Sequential(*list(head)[:-1], folded)
        self.deterministic_output = m.distribution.as_deterministic_output_module()

        self.register_buffer("frame_index", m.frame_index.clone())
        self.register_buffer("split_cap_speed", m.split_cap_speed.clone())
        self.register_buffer("leg_rest_idx", m.leg_rest_idx.clone())
        self.register_buffer("wheel_action_mask", m.wheel_action_mask.clone())
        self.register_buffer("wheel_ff_weight", m.wheel_ff_weight.clone())
        self.register_buffer("wheel_ff_side", m.wheel_ff_side.clone())
        self.register_buffer("wheel_ff_out_gain", m.wheel_ff_out_gain.clone())
        self.register_buffer("wheel_ff_comp", m.wheel_ff_comp.clone())
        self.history_long: int = m.history_long
        self.history_short: int = m.history_short
        self.frame_dim: int = m.frame_dim
        self.wheel_ff_window: int = m.wheel_ff_window
        self.wz_col: int = m.wz_col
        self.leg_long_out: int = m.leg_long_out_dim
        self.leg_short_out: int = m.leg_short_out_dim
        self.wheel_target_max: float = m.wheel_target_max
        self.wheel_target_knee: float = m.wheel_target_knee
        self.has_mirror: bool = bool(getattr(m, "mirror", False))
        if self.has_mirror:
            oi, os_, ai, as_ = m.mirror_obs_idx, m.mirror_obs_sgn, m.mirror_act_idx, m.mirror_act_sgn
        else:
            oi = ai = torch.zeros(0, dtype=torch.long)
            os_ = as_ = torch.zeros(0)
        self.register_buffer("mirror_obs_idx", oi.clone())
        self.register_buffer("mirror_obs_sgn", os_.clone())
        self.register_buffer("mirror_act_idx", ai.clone())
        self.register_buffer("mirror_act_sgn", as_.clone())

    def _mean(self, x: torch.Tensor) -> torch.Tensor:
        x = self.obs_normalizer(x)
        b = x.shape[0]
        seq = x.index_select(1, self.frame_index).view(b, self.history_long, self.frame_dim)
        vx = seq[:, :, 0]
        v_wheels = torch.sign(vx) * torch.minimum(vx.abs(), self.split_cap_speed)
        leg_seq = torch.cat([(vx - v_wheels).unsqueeze(-1), seq.index_select(2, self.leg_rest_idx)], dim=-1)
        wheel_seq = torch.cat([v_wheels.unsqueeze(-1), seq[:, :, 1:]], dim=-1)
        h = self.history_long
        s0 = h - self.history_short
        hs = self.short(torch.cat([leg_seq[:, s0:].flatten(1), wheel_seq[:, s0:].flatten(1)], dim=-1))
        hl = self.long(torch.cat([leg_seq, wheel_seq], dim=-1))
        v = self.est(hl)
        n_s, n_l = self.leg_short_out, self.leg_long_out
        latent = torch.cat(
            [hs[:, :n_s], hl[:, :n_l], leg_seq[:, -1], v[:, :3], hs[:, n_s:], hl[:, n_l:], wheel_seq[:, -1], v[:, 3:]],
            dim=-1,
        )
        out = self.head(latent)
        window = wheel_seq[:, h - self.wheel_ff_window :]
        cmd = torch.stack([window[:, :, 0].mean(-1), window[:, :, self.wz_col].mean(-1)], dim=-1)
        ff = wheel_ff_actions(cmd, self.wheel_ff_weight, self.wheel_ff_side, self.wheel_ff_out_gain, self.wheel_ff_comp)
        # The soft limit acts on the wheel columns only (ff is 0 on the leg ones).
        wheel = out + ff
        if self.wheel_target_max > 0.0:
            wheel = soft_limit(wheel, self.wheel_target_knee, self.wheel_target_max)
        return torch.where(self.wheel_action_mask, wheel, out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.has_mirror:
            n = x.shape[0]
            x_m = x.index_select(1, self.mirror_obs_idx) * self.mirror_obs_sgn
            both = self._mean(torch.cat([x, x_m], dim=0))
            out = 0.5 * (both[:n] + both[n:].index_select(1, self.mirror_act_idx) * self.mirror_act_sgn)
        else:
            out = self._mean(x)
        return self.deterministic_output(out)

    @torch.jit.export
    def reset(self) -> None:
        pass


# ------------------------------------------------------------------- main
def _load_actor(ckpt: Path) -> SplitVpiesActor:
    with open(ckpt.parent / "params" / "agent.yaml") as f:
        cfg = yaml.unsafe_load(f)["actor"]
    kw = {k: v for k, v in cfg.items() if k != "class_name" and v is not None and not k.startswith("rnn_")}
    width = sum(cfg["term_dims"]) * cfg["history_long"]

    def obs(n: int) -> TensorDict:
        return TensorDict(
            {"actor": torch.zeros(n, width), "critic": torch.zeros(n, 10),
             "vel_target": torch.zeros(n, 3), "leg_vel_target": torch.zeros(n, 3)},
            batch_size=[n],
        )

    actor = SplitVpiesActor(obs(2), {"actor": ["actor"], "critic": ["critic"]}, "actor", NUM_ACTIONS, **kw)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    actor.load_state_dict(sd, strict=True)
    return actor.eval()


def _time(fn, x: torch.Tensor, n: int = 2000) -> float:
    with torch.no_grad():
        for _ in range(200):
            fn(x)
        t0 = time.perf_counter()
        for _ in range(n):
            fn(x)
    return (time.perf_counter() - t0) / n * 1e3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint", type=Path, help="stage 2 model_<N>.pt (params/agent.yaml next to it)")
    ap.add_argument("--out", type=Path, default=None, help="default: <checkpoint stem>_fused_jit.pt")
    args = ap.parse_args()
    torch.set_num_threads(1)

    ckpt = args.checkpoint.resolve()
    actor = _load_actor(ckpt)
    # Frozen: weights and settings become constants (exact; portable, unlike
    # optimize_for_inference, which may insert x86-only MKLDNN ops).
    fused = torch.jit.freeze(torch.jit.script(FusedSplitVpiesPolicy(actor).eval()), preserved_attrs=["reset", "frame_index"])
    ref_path = ckpt.with_name(f"{ckpt.stem}_jit.pt")
    ref = torch.jit.load(str(ref_path)) if ref_path.exists() else torch.jit.script(actor.as_jit().eval())
    print(f"reference: {ref_path if ref_path.exists() else 'fresh unfused export'}")

    # Check on random inputs with forward commands across the split (-1 .. 7 m/s).
    g = torch.Generator().manual_seed(0)
    width = actor.frame_index.numel()
    x = torch.randn(512, width, generator=g) * 0.5
    x[:, actor.frame_index.view(actor.history_long, actor.frame_dim)[:, 0]] = (
        torch.rand(512, 1, generator=g) * 8.0 - 1.0
    )
    with torch.no_grad():
        err = (fused(x) - ref(x)).abs().max().item()
        err1 = max((fused(x[i : i + 1]) - ref(x[i : i + 1])).abs().max().item() for i in range(32))
    print(f"max |fused - reference|: batch 512 {err:.2e}, batch 1 {err1:.2e}")
    if max(err, err1) > 1e-4:
        raise SystemExit("fused export does not match the reference; not saved")

    out = args.out or ckpt.with_name(f"{ckpt.stem}_fused_jit.pt")
    fused.save(str(out))
    back = torch.jit.load(str(out))
    with torch.no_grad():
        print(f"reloaded max |diff|: {(back(x) - ref(x)).abs().max().item():.2e}")
    x1 = x[:1]
    print(f"1 thread, batch 1: reference {_time(ref, x1):.3f} ms, fused {_time(back, x1):.3f} ms")
    print(f"saved {out}")


if __name__ == "__main__":
    main()

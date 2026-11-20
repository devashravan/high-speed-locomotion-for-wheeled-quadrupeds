#!/usr/bin/env python3
"""Record estimator-probe data: drive an existing policy in an estimator-probe
env and save, every few steps, a 50-frame actor history with the true values
an estimator head would have to predict.

Step 1 of the estimator probe (repo ``docs/research_workflow.md``; env and
labels: ``xterra_loco/mjlab/tasks/velocity/config/dhav1w/estimator_probe_env_cfg.py``).
Step 2 is ``scripts/mjlab/estimator_probe_fit.py``.

The policy is the donor's TorchScript export (``model_<N>_jit.pt``, the file
Deva's sweep runs). It reads the env's ``actor`` group, which is the donor's
own training input (same terms, history and noise). The recorded
``probe_history`` group holds the same terms with 50 frames.

Usage (repo root, conda env ``dhav``):

    python scripts/mjlab/estimator_probe_record.py \\
        --task xTerra-Mjlab-Velocity-EstimatorProbeRobust3-Dhav1w-Phase3 \\
        --policy ~/keep_16nov/robust3_1000/model_1000_jit.pt \\
        --out analysis/estimator_probe/robust3_1000 --device cuda:0

Output (``--out``): ``chunk_<k>.pt`` files (``hist`` [N, 50*60] float16,
term-major as the actor sees it; ``labels`` [N, 18]; ``env_id``, ``step``,
``ep_len``, ``cmd`` [N, 3], ``terrain_type``, ``terrain_level``) and
``meta.json`` (term names and per-frame sizes, label names, terrain names,
settings, fall count).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

# Import xterra_loco from this repo (it is not an installed package), as train.py does.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mjlab.tasks  # noqa: F401, E402
import xterra_loco.mjlab.tasks  # noqa: F401, E402
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.estimator_probe_env_cfg import (
    PROBE_HISTORY_LEN,
    PROBE_LABELS,
)

POLICY_DT = 0.02


def _term_frame_dims(uw: ManagerBasedRlEnv, group: str, history: int) -> tuple[list[str], list[int]]:
    om = uw.observation_manager
    names = list(om.active_terms[group])
    dims = []
    for shape in om.group_obs_term_dim[group]:
        n = 1
        for s in shape:
            n *= int(s)
        assert n % history == 0, f"{group}: term width {n} is not a multiple of history {history}"
        dims.append(n // history)
    return names, dims


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--policy", required=True, help="donor model_<N>_jit.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--duration-s", type=float, default=60.0, help="simulated seconds")
    ap.add_argument("--every", type=int, default=10, help="record every N policy steps (10 = 0.2 s)")
    ap.add_argument("--chunk-records", type=int, default=50, help="records per chunk file")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device
    torch.manual_seed(a.seed)

    env_cfg = load_env_cfg(a.task)
    env_cfg.scene.num_envs = a.num_envs
    env_cfg.seed = a.seed
    agent_cfg = load_rl_cfg(a.task)
    uw = ManagerBasedRlEnv(cfg=env_cfg, device=dev, render_mode=None)
    env = RslRlVecEnvWrapper(uw, clip_actions=agent_cfg.clip_actions)

    policy = torch.jit.load(a.policy, map_location=dev).eval()
    obs = env.get_observations()
    actor_dim = obs["actor"].shape[-1]
    with torch.no_grad():
        n_act = policy(obs["actor"][:1]).shape[-1]
    print(f"# {a.task}\n# policy {a.policy}: actor input {actor_dim}, actions {n_act}")

    h_names, h_dims = _term_frame_dims(uw, "probe_history", PROBE_HISTORY_LEN)
    label_names = [n for _, names in PROBE_LABELS for n in names]
    assert obs["probe_labels"].shape[-1] == len(label_names), (
        f"probe_labels width {obs['probe_labels'].shape[-1]} != {len(label_names)} label names"
    )
    terrain = getattr(uw.scene, "terrain", None)
    gen = env_cfg.scene.terrain.terrain_generator
    terrain_names = list(gen.sub_terrains.keys()) if gen is not None else []
    cmd_term = uw.command_manager.get_term("twist")

    n_steps = int(round(a.duration_s / POLICY_DT))
    buf: dict[str, list[torch.Tensor]] = {}
    chunk, n_records, n_samples, falls, timeouts = 0, 0, 0, 0, 0
    vx_sum, vx_n = 0.0, 0
    t0 = time.time()

    def flush() -> None:
        nonlocal chunk, buf
        if not buf:
            return
        data = {k: torch.cat(v).cpu() for k, v in buf.items()}
        torch.save(data, out / f"chunk_{chunk:03d}.pt")
        chunk += 1
        buf = {}

    payload_params = (
        {k: v for k, v in env_cfg.events["payload"].params.items() if k != "asset_cfg"}
        if "payload" in env_cfg.events else None
    )

    def write_meta(done: bool) -> None:
        """Written at the start and after every chunk, so a run that is
        stopped early is still usable by the fit script."""
        meta = {
            "task": a.task,
            "policy": str(a.policy),
            "num_envs": a.num_envs,
            "duration_s": a.duration_s,
            "every": a.every,
            "seed": a.seed,
            "history": PROBE_HISTORY_LEN,
            "actor_input_dim": actor_dim,
            "term_names": h_names,
            "term_frame_dims": h_dims,
            "label_groups": [[g, list(n)] for g, n in PROBE_LABELS],
            "label_names": label_names,
            "terrain_names": terrain_names,
            "payload_event": payload_params,
            "complete": done,
            "samples": n_samples,
            "chunks": chunk,
            "falls": falls,
            "timeouts": timeouts,
            "mean_vx": vx_sum / max(vx_n, 1),
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    write_meta(done=False)

    for step in range(n_steps):
        with torch.no_grad():
            act = policy(obs["actor"])
        obs, _, dones, extras = env.step(act)
        to = extras.get("time_outs", torch.zeros_like(dones)).bool()
        falls += int((dones.bool() & ~to).sum())
        timeouts += int((dones.bool() & to).sum())
        vx_sum += float(obs["probe_labels"][:, 0].sum())
        vx_n += obs["probe_labels"].shape[0]

        if step % a.every:
            continue
        ep_len = uw.episode_length_buf
        keep = ep_len >= PROBE_HISTORY_LEN  # every history frame is from this episode
        if not bool(keep.any()):
            continue
        ids = torch.nonzero(keep).squeeze(-1)
        rec = {
            "hist": obs["probe_history"][ids].to(torch.float16),
            "labels": obs["probe_labels"][ids].float(),
            "env_id": ids.to(torch.int32),
            "step": torch.full((ids.numel(),), step, dtype=torch.int32, device=ids.device),
            "ep_len": ep_len[ids].to(torch.int32),
            "cmd": cmd_term.command[ids].float(),
        }
        if terrain is not None and getattr(terrain, "terrain_types", None) is not None:
            rec["terrain_type"] = terrain.terrain_types[ids].to(torch.int16)
            rec["terrain_level"] = terrain.terrain_levels[ids].to(torch.int16)
        for k, v in rec.items():
            buf.setdefault(k, []).append(v)
        n_records += 1
        n_samples += ids.numel()
        if n_records % a.chunk_records == 0:
            flush()
            write_meta(done=False)
            print(f"  t={step * POLICY_DT:6.1f} s  samples {n_samples}  falls {falls}  "
                  f"timeouts {timeouts}  mean vx {vx_sum / max(vx_n, 1):.2f}  ({time.time() - t0:.0f} s)",
                  flush=True)
    flush()

    write_meta(done=True)
    print(f"# wrote {n_samples} samples in {chunk} chunks to {out} "
          f"(falls {falls}, timeouts {timeouts}, {time.time() - t0:.0f} s)")
    env.close()


if __name__ == "__main__":
    main()

"""Non-finite observation guard for the rsl-rl learn loop (pure torch).

rsl-rl's ``check_nan`` aborts the whole run on the first NaN in any obs group.
Two VPIES runs died that way with the ACTOR group finite (so joint state, IMU
angular velocity and actions were fine) and NaN only in the CRITIC group, i.e.
in a critic-only sensor term (height scan, foot terrain patch, velocimeter,
contact terms). One env's sensor glitch should not end a multi-hour run.

``guard_step`` wraps ``env.step``: every obs group is passed through
``nan_to_num`` (NaN -> 0, +-inf -> +-``clip``, the repo-wide obs clip; finite
values are untouched, so a run that never sees a NaN is bit-identical), the
number of affected envs is logged as ``Metrics/nonfinite_obs_envs``, and the
first ``max_reports`` events print WHICH term carried the NaN, so the culprit
sensor can be fixed at the source.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

LOG_KEY = "Metrics/nonfinite_obs_envs"


def term_slices(
    active_terms: dict[str, list[str]], term_dims: dict[str, list]
) -> dict[str, list[tuple[str, int, int]]]:
    """``{group: [(term, start, end), ...]}`` column ranges of each obs term."""
    out: dict[str, list[tuple[str, int, int]]] = {}
    for group, names in active_terms.items():
        start, cols = 0, []
        for name, dims in zip(names, term_dims[group]):
            n = 1
            for d in dims if isinstance(dims, (tuple, list)) else (dims,):
                n *= int(d)
            cols.append((name, start, start + n))
            start += n
        out[group] = cols
    return out


def guard_step(
    step: Callable,
    slices: dict[str, list[tuple[str, int, int]]],
    clip: float = 100.0,
    max_reports: int = 20,
) -> Callable:
    state = {"reports": 0, "events": 0}

    def guarded(actions):
        obs, rewards, dones, extras = step(actions)
        bad_env = None
        culprits: list[str] = []
        for group in list(obs.keys()):
            t = obs[group]
            bad = ~torch.isfinite(t)
            row_bad = bad.any(dim=-1)
            bad_env = row_bad if bad_env is None else (bad_env | row_bad)
            obs[group] = torch.nan_to_num(t, nan=0.0, posinf=clip, neginf=-clip)
            if state["reports"] < max_reports and bool(row_bad.any()):
                col_bad = bad.any(dim=0)
                for name, a, b in slices.get(group, []):
                    if bool(col_bad[a:b].any()):
                        culprits.append(f"{group}/{name}")
        n_bad = bad_env.sum().float() if bad_env is not None else torch.zeros(())
        if culprits:
            state["reports"] += 1
            state["events"] += 1
            print(
                f"[WARN] non-finite obs in {int(n_bad)} env(s), terms {culprits}; "
                f"replaced (NaN->0, inf->+-{clip:g}). Report {state['reports']}/{max_reports}."
            )
        log = extras.setdefault("log", {})
        log[LOG_KEY] = n_bad
        return obs, rewards, dones, extras

    return guarded

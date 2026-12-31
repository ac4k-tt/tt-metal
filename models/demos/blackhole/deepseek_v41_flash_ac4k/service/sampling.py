# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Prepare sampling controls in user-major order without advancing a generator twice."""

import torch


def _rows(values, default, batch):
    values = list(values) if isinstance(values, (list, tuple)) else [values]
    values = [default if value is None else value for value in values]
    return (values + [values[-1] if values else default] * batch)[:batch]


def _columns(temperature, top_k, top_p, batch):
    t = torch.tensor(_rows(temperature, 0.0, batch), dtype=torch.float32)
    k = torch.tensor(_rows(top_k, 0, batch), dtype=torch.float32)
    p = torch.tensor(_rows(top_p, 1.0, batch), dtype=torch.float32)
    greedy = ((t <= 0) | (k == 1)).float()
    inv_t = torch.where(t > 0, 1.0 / t.clamp(min=1e-6), torch.ones(batch))
    return inv_t, k, p, greedy


def _uniforms(gens, batch):
    if isinstance(gens, (list, tuple)):
        # Preserve the original per-generator draw order for users that
        # intentionally share a single RNG stream.
        groups = {}
        for row in range(batch):
            generator = gens[row % len(gens)]
            groups.setdefault(generator, []).append(row)
        draws = torch.empty(batch)
        for generator, indices in groups.items():
            draws[torch.tensor(indices)] = torch.rand(len(indices), generator=generator)
    else:
        draws = torch.rand(batch, generator=gens)
    return draws.clamp(max=1 - 1e-7)


def sampling_rows(temperature, top_k, top_p, gens, B):
    inv_t, k, p, greedy = _columns(temperature, top_k, top_p, B)
    return inv_t, k, p, _uniforms(gens, B), greedy


def set_block_parameters(runner, cached):
    """One independent uniform per row. Only template columns can survive a round."""
    cfg, n, batch = runner.sample_cfg, runner.n, runner.B
    count = n * batch

    def repeat(values):
        users = values if isinstance(values, (list, tuple)) else [values] * batch
        return [value for value in users for _ in range(n)]

    gens = cfg["gens"]
    if isinstance(gens, (list, tuple)):
        gens = repeat(gens)
    params = cfg["temperature"], cfg["top_k"], cfg["top_p"]
    if not cached or not hasattr(runner.samp, "set_params_tmpl"):
        runner.samp.set_params(*sampling_rows(*(repeat(value) for value in params), gens, count))
        return
    key = tuple(map(repr, params))
    if key != getattr(runner, "_sp_key", None):
        runner.samp.set_params_tmpl(*_columns(*(repeat(value) for value in params), count))
        runner._sp_key = key
    runner.samp.set_params_u(_uniforms(gens, count))

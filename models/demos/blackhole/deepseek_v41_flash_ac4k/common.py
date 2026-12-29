# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.common import _env_setup
from models.demos.blackhole.deepseek_v41_flash.tt.model_args import PAGE_TOKENS, DSV41ModelArgs
from models.tt_transformers.tt.common import PagedAttentionConfig


def create_tt_model(
    mesh_device,
    max_batch_size,
    max_seq_len,
    paged_attention_config: PagedAttentionConfig = None,
    layer_ids=None,
    kv_dtype=ttnn.bfloat16,
    log=print,
):
    """-> (model_args, model, tt_kv_cache, state_dict). ``tt_kv_cache`` is the ``PagedKVPool`` (the one pool prefill writes and decode reads);
    weights are read layer by layer from the checkpoint (no ``state_dict`` object): ``state_dict`` is None."""

    from .model import Ac4kModel

    kv_dtype = _env_setup(kv_dtype, max_batch_size, max_seq_len, mesh_device.shape[0])

    args = DSV41ModelArgs(mesh_device, max_batch_size, max_seq_len, layer_ids, paged_attention_config)
    if paged_attention_config is not None:
        assert paged_attention_config.block_size == PAGE_TOKENS, "the DSV4.1 paged pool uses 128-token pages"
    num_pages = paged_attention_config.max_num_blocks if paged_attention_config is not None else None
    from models.demos.blackhole.deepseek_v41_flash.tt.build_slots import build_slot

    n_layers = args.n_layers
    with build_slot(
        n_layers, log=log
    ):  # cluster-wide cap on concurrent full builds (NFS weight reads), see tt/build_slots.py
        model = Ac4kModel(mesh_device, args, max_ctx=max_seq_len, num_pages=num_pages, kv_dtype=kv_dtype, log=log)
    return args, model, model.pool, None

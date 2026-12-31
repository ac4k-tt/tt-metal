# SPDX-License-Identifier: Apache-2.0
"""Forward a pending Draft packet to Verify on CQ0, before waiting for its host copy."""

from contextlib import contextmanager

import torch


class ProposalTransfer:
    """A live offer belongs to the last pending replay, in physical slot order."""

    def __init__(self, adapter, pending, users):
        self.adapter = adapter
        self.pending = pending
        self.users = users
        if pending is None:
            # An adaptive choice has already read the confidence fields.
            return
        runner = pending["runner"]
        # The inherited adapter and runner would otherwise drain this packet
        # at entry. Restore it as soon as the consumer is in the same queue.
        self.tail, runner._tail = runner._tail, None
        adapter._tail_pending = None
        adapter._lazy_offer = None

    def collect(self):
        if self.pending is not None:
            adapter = self.adapter
            self.pending["runner"]._tail = self.tail
            adapter._tail_pending, self.pending = self.pending, None
            adapter._resolve_tail()

    def mirror(self, tokens, control):
        """The plugin compares the actual proposal IDs. Update its CPU view during Verify."""
        self.collect()
        b, n = tokens.shape
        drafts = self.adapter.spec_drafts.numpy()[self.users, : n - 1]
        tokens.numpy()[self.users, 1:] = drafts
        pages = control.numpy().reshape(4, -1, 32)
        ids = pages[:, 1, 8 : 8 + 6 * (b // 4)].reshape(4, b // 4, 6)
        for user, values in zip(self.users, drafts, strict=True):
            group, slot = divmod(user, b // 4)
            ids[group, slot, 1:n] = values


def _width(adapter, pending, users, offered):
    lazy = getattr(adapter, "_lazy_offer", None)
    if not lazy or not users or pending["pp"] is None:
        return None
    # Only pending rows whose seed the plugin confirmed may use this packet.
    # A reseed, a suspended slot from another round or a shortened offer uses
    # the ordinary release path with its per-row caps and grammar handling.
    if not set(users).issubset(set(lazy).intersection(pending["pp"].tolist(), adapter._lazy_users)):
        return None
    k = adapter.spec.k
    if adapter.spec_adapt is not None:
        if adapter.spec.ad.policy in ("k3", "k5"):
            # A pinned width does not depend on the pending confidence.
            # Keep context limits and the release's live K switch.
            op = torch.tensor(lazy)
            k = adapter.spec.choose(
                adapter.spec_conf[op],
                torch.ones(len(lazy), dtype=torch.bool),
                max_pos=int(adapter.book.n[op].max()) + k + 1,
                bucket=adapter._load_bucket(),
            )
        else:
            # The scheduler still needs scores for adaptive K, but the IDs
            # reside in the same device buffer after the choice.
            adapter._resolve_tail()
            k = adapter._lazy_kk
    return k if k in (3, 5) and min(offered) >= k else None


@contextmanager
def proposal_transfer(adapter, users, offered, *, structured):
    """Use device IDs on full lazy offers. All other paths keep the existing input contract."""
    pending = getattr(adapter, "_tail_pending", None)
    width = _width(adapter, pending, users, offered) if pending is not None and not structured else None
    if width is None:
        adapter._resolve_tail()
        yield
        return

    verify = adapter.m.ac4k_verify
    if adapter._tail_pending is not None:
        if adapter.spec_adapt is not None:
            adapter.choose_hist[width] = adapter.choose_hist.get(width, 0) + 1
        adapter._lazy_kk = width
    transfer = ProposalTransfer(adapter, adapter._tail_pending, users)
    verify.transfer = transfer
    try:
        yield
    finally:
        verify.transfer = None
        transfer.collect()

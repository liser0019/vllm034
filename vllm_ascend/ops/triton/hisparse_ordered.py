# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Emit ordered causal indices when no TopK cutoff is possible."""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["requests"])
def _short_indices(ends, lengths, output, requests, REQUEST_TILE: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    req = tl.arange(0, REQUEST_TILE)
    boundaries = tl.load(ends + req, req < requests, other=2147483647)
    owner = tl.sum((boundaries <= row).to(tl.int32), axis=0)
    end = tl.load(ends + owner, owner < requests, other=0)
    length = tl.load(lengths + owner, owner < requests, other=0)
    visible = tl.where(owner < requests, length - (end - row - 1), 0)
    col = tl.arange(0, K)
    tl.store(output + row * K + col, tl.where(col < visible, col, -1))


def short_ordered_indices(ends, lengths, output):
    """Emit all visible indices when the entire page table has fewer than K tokens."""
    _short_indices[(output.size(0),)](
        ends, lengths, output, lengths.numel(), REQUEST_TILE=triton.next_power_of_2(lengths.numel()), K=2048
    )
    return output

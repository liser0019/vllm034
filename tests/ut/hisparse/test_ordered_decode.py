# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode shape and per-layer contracts. These tests allocate CPU tensors only."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.hisparse.ordered_plan import OrderedPlan
from vllm_ascend.hisparse.ordered_qli import ordered_bf16, ordered_qli, supports_ordered_bf16, supports_ordered_qli


@pytest.mark.parametrize("cores", [56, 64])
@pytest.mark.parametrize("width", range(1, 9))
def test_one_wave_per_capture(monkeypatch, cores, width):
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(vector_core_num=cores)),
        raising=False,
    )
    monkeypatch.setattr(torch.ops._C_ascend, "hisparse_ordered_resolve", Mock(), raising=False)
    capacity = max(4096, width * 2048)
    plan = OrderedPlan(32, capacity, torch.device("cpu"))
    assert plan.team_for(0) is None
    for batch in range(1, 33):
        team = plan.team_for(batch)
        if batch * 4 <= cores:
            assert team == 4
        elif batch * 2 <= cores:
            assert team == 2
        elif capacity == 8192:
            assert team == 0
        else:
            assert team is None


def test_per_layer_precision():
    impl = SimpleNamespace(n_head=32, head_dim=128, topk_tokens=2048, enable_sparse_li_c8=False)
    wrapper = SimpleNamespace(impl=impl)
    assert supports_ordered_bf16(wrapper) and not supports_ordered_qli(wrapper)
    impl.enable_sparse_li_c8 = True
    impl.c8_k_cache_dtype = torch.float8_e4m3fn
    impl.c8_k_scale_cache_dtype = torch.float32
    assert supports_ordered_qli(wrapper) and not supports_ordered_bf16(wrapper)
    impl.c8_k_cache_dtype = torch.int8
    assert not supports_ordered_qli(wrapper) and not supports_ordered_bf16(wrapper)


@pytest.mark.parametrize("quantized", [False, True])
def test_ordered_selectors_keep_prebuilt_lengths_and_return_native_tensor(monkeypatch, quantized):
    from vllm_ascend.attention.indexer import QLIMetadata, QLIMetadataConfig

    dtype = torch.float8_e4m3fn if quantized else torch.bfloat16
    q = torch.empty((8, 32, 128), dtype=dtype)
    k = torch.empty((32, 128, 1, 128), dtype=dtype)
    weights = torch.empty((8, 160), dtype=torch.bfloat16)[:, 128:]
    offsets = torch.tensor([0, 4, 8], dtype=torch.int32)
    lengths = torch.tensor([3000, 4000], dtype=torch.int32)
    info = QLIMetadata(QLIMetadataConfig(32, 128, 1), offsets, lengths, torch.empty(1024, dtype=torch.int32))
    meta = SimpleNamespace(
        ordered_qli_inputs=info,
        actual_seq_lengths_key=lengths,
        query_start_loc=offsets,
        actual_seq_lengths_query=offsets[1:],
        block_table=torch.zeros((2, 32), dtype=torch.int32),
    )
    indexer = SimpleNamespace(
        k_cache=SimpleNamespace(kv_cache=(k, torch.empty(32, 128, 1, 1))), n_head=32, head_dim=128, topk_tokens=2048
    )
    expected = torch.empty((8, 1, 2048), dtype=torch.int32)
    op = Mock(return_value=(expected, None) if quantized else expected)
    if quantized:
        monkeypatch.setattr(
            torch.ops._C_ascend,
            "npu_quant_lightning_indexer_v2_metadata",
            Mock(side_effect=AssertionError),
            raising=False,
        )
        monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v3", op, raising=False)
        assert ordered_qli(q, weights, indexer, meta, torch.empty(8, 32)) is expected
        assert op.call_args.kwargs["candidate_mode"] == 4
        assert op.call_args.kwargs["cu_seqlens_q"] is offsets
        assert op.call_args.kwargs["seqused_k"] is lengths
        assert op.call_args.kwargs["metadata"] is info.metadata
        assert op.call_args.args[2].data_ptr() == weights.untyped_storage().data_ptr()
    else:
        monkeypatch.setattr(torch.ops._C_ascend, "npu_lightning_indexer_bf_ordered_s2", op, raising=False)
        assert ordered_bf16(q, weights, indexer, meta, None, width=4) is expected
        assert op.call_args.args[3] is offsets and op.call_args.args[4] is lengths
        assert op.call_args.args[6] is info.metadata
        assert op.call_args.args[7] == 4
        assert op.call_args.args[2].dtype == torch.float32

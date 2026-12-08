# Copyright 2026 Huawei Technologies Co., Ltd.

import torch

import pytest
from fsdp_turbo.ops.registry import set_ops_backend_config
from fsdp_turbo.utils.device import set_accelerator_compatible

try:
    set_accelerator_compatible()
except RuntimeError:
    pass
acc = torch.accelerator.current_accelerator()
requires_npu = pytest.mark.skipif(acc is None or acc.type != "npu", reason="requires NPU")


@requires_npu
def test_ascendc_supports_kv_residual():
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm
    from fsdp_turbo.ops.cpu.qsa import qsa_reference_mask
    from fsdp_turbo.ops.qsa_indexer import qsa_indexer

    torch.manual_seed(23)
    query = torch.randn(1, 12, 2, 128, dtype=torch.bfloat16, device=acc.type)
    keys = torch.randn(1, 15, 128, dtype=torch.bfloat16, device=acc.type)
    cos = torch.randn(1, 15, 128, dtype=torch.bfloat16, device=acc.type)
    sin = torch.randn(1, 15, 128, dtype=torch.bfloat16, device=acc.type)
    keep = torch.ones(12, 15, dtype=torch.bool, device=acc.type).tril(diagonal=3).view(1, 1, 12, 15)
    norm = Qwen4ExpTextRMSNorm(128).to(acc.type)
    set_ops_backend_config({"qsa_indexer": "ascendc"})
    actual = qsa_indexer(
        query,
        keys,
        cos,
        sin,
        keep,
        norm,
        rms_norm_eps=norm.eps,
        token_budget=8,
        compress_ratio=4,
        id2mask_implementation="eager",
    )
    expected = qsa_reference_mask(
        query,
        keys,
        cos,
        sin,
        keep,
        norm.weight,
        rms_norm_eps=norm.eps,
        token_budget=8,
        compress_ratio=4,
    )
    torch.testing.assert_close(actual, expected)
    set_ops_backend_config({})

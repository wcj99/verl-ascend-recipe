# Copyright 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0.
"""Qwen3.8/Qwen4Exp QSA indexer dispatched through the ops registry."""

import torch

from fsdp_turbo.ops.registry import dispatch_op
from . import qsa_indexer_eager  # noqa: F401
from . import qsa_indexer_ascendc  # noqa: F401


def qsa_indexer(
    index_queries: torch.Tensor,
    raw_keys: torch.Tensor | None,
    full_cos: torch.Tensor | None,
    full_sin: torch.Tensor | None,
    attention_mask: torch.Tensor,
    k_norm,
    *,
    rms_norm_eps: float,
    token_budget: int,
    compress_ratio: int,
    id2mask_implementation: str = "eager",
    return_token_ids: bool = False,
    block_keys: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select QSA tokens with the ops backend configured for ``qsa_indexer``."""
    return dispatch_op(
        "qsa_indexer",
        index_queries,
        raw_keys,
        full_cos,
        full_sin,
        attention_mask,
        k_norm,
        rms_norm_eps=rms_norm_eps,
        token_budget=token_budget,
        compress_ratio=compress_ratio,
        id2mask_implementation=id2mask_implementation,
        return_token_ids=return_token_ids,
        block_keys=block_keys,
    )


__all__ = ["qsa_indexer"]

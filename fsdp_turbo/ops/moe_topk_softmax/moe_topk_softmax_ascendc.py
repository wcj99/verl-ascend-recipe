# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch

from fsdp_turbo.ops.registry import register_op


class _SoftmaxTopK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, bias, k, scale):
        import torch_npu

        weights, ids, _ = torch_npu.npu_moe_gating_top_k(
            logits.float(),
            k=k,
            bias=bias.float(),
            k_group=1,
            group_count=1,
            group_select_mode=0,
            renorm=0,
            norm_type=0,
            out_flag=False,
            routed_scaling_factor=scale,
            eps=1e-20,
        )
        ctx.save_for_backward(logits, ids)
        ctx.mark_non_differentiable(ids)
        ctx.scale = scale
        return weights, ids

    @staticmethod
    def backward(ctx, grad_weights, _grad_ids):
        logits, ids = ctx.saved_tensors
        probs = logits.float().softmax(-1)
        grad_probs = torch.zeros_like(probs).scatter_(-1, ids.long(), grad_weights.float() * ctx.scale)
        return (
            (probs * (grad_probs - (grad_probs * probs).sum(-1, keepdim=True))).to(logits.dtype),
            None,
            None,
            None,
        )


@register_op("moe_topk_softmax", "ascendc", devices=("npu",))
def moe_topk_softmax_ascendc(
    logits: torch.Tensor, bias: torch.Tensor, k: int, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select experts with the correction bias and return their scaled, unbiased probabilities."""
    return _SoftmaxTopK.apply(logits, bias, k, scale)

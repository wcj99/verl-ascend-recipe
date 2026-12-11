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


class _NZLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        from torch_npu import Format, npu_format_cast

        ctx.save_for_backward(x, weight)
        weight_nz = npu_format_cast(weight.T.contiguous(), Format.FRACTAL_NZ)
        flat = x.reshape(-1, x.size(-1))
        return torch.matmul(flat, weight_nz).reshape(*x.shape[:-1], weight.size(0))

    @staticmethod
    def backward(ctx, grad_output):
        # matmul_backward on Ascend 950 requires the original ND weights.
        x, weight = ctx.saved_tensors
        grad_x = grad_output @ weight if ctx.needs_input_grad[0] else None
        grad_weight = None
        if ctx.needs_input_grad[1]:
            grad_weight = grad_output.reshape(-1, weight.size(0)).T @ x.reshape(-1, weight.size(1))
        return grad_x, grad_weight


@register_op("nz_linear", "ascendc", devices=("npu",))
def nz_linear_ascendc(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Multiply by the transposed weight in FRACTAL_NZ layout."""
    return _NZLinear.apply(x, weight)

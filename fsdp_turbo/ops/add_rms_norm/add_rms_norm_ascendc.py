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


class _AddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        import torch_npu

        output, rstd, summed = torch_npu.npu_add_rms_norm(x, residual, weight, eps)
        ctx.save_for_backward(x, residual, weight, rstd)
        ctx.set_materialize_grads(False)
        return output, summed

    @staticmethod
    def backward(ctx, grad_output, grad_sum):
        x, residual, weight, rstd = ctx.saved_tensors
        grad = grad_sum
        grad_weight = None
        if grad_output is not None:
            # The kernel normalizes the FP32 sum before rounding the residual output.
            norm = (x.float() + residual.float()) * rstd
            weighted = grad_output.float() * weight.float()
            grad = (weighted - norm * (weighted * norm).mean(-1, keepdim=True)) * rstd
            if grad_sum is not None:
                grad = grad + grad_sum.float()
            grad_weight = (grad_output.float() * norm).sum_to_size(weight.shape).to(weight.dtype)
        return grad.to(x.dtype), grad.to(residual.dtype), grad_weight, None


@register_op("add_rms_norm", "ascendc", devices=("npu",))
def add_rms_norm_ascendc(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the RMS-normalized residual sum and the sum rounded to the input dtype."""
    return _AddRMSNorm.apply(x, residual, weight, eps)

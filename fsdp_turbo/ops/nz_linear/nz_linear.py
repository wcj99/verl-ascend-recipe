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

from fsdp_turbo.ops.registry import dispatch_op
from . import nz_linear_ascendc, nz_linear_eager  # noqa: F401


def nz_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Apply a bias-free linear projection with an [out, in] weight in Ascend prefill layout."""
    return dispatch_op("nz_linear", x, weight)

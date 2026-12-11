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


"""LongCat-2.5 multimodal causal language model for training."""

import logging
import math
from itertools import accumulate, pairwise

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLRMSNorm,
    Qwen2_5_VLVisionBlock,
    Qwen2_5_VLVisionAttention,
    apply_rotary_pos_emb_vision,
    Qwen2_5_VLVisionRotaryEmbedding,
    Qwen2_5_VisionTransformerPretrainedModel,
)

from fsdp_turbo.distributed.context_parallel.batch import split_tensor_to_group
from fsdp_turbo.distributed.context_parallel.communication import (
    gather_forward_split_backward,
    kv_all_gather_forward_reduce_scatter_backward,
)
from fsdp_turbo.distributed.context_parallel.loss import cp_all_reduce_forward_backward
from fsdp_turbo.distributed.context_parallel.sequence_partition import SequencePartitionPlan, pad_tensor_to_length
from fsdp_turbo.distributed.context_parallel.ulysses.utils import ulysses_all_to_all

from fsdp_turbo.ops.add_rms_norm import add_rms_norm
from fsdp_turbo.ops.nz_linear import nz_linear
from fsdp_turbo.ops.rms_norm import rms_norm
from fsdp_turbo.ops.moe import grouped_matmul, permute, swiglu, unpermute
from fsdp_turbo.ops.moe_topk_softmax import moe_topk_softmax
from fsdp_turbo.ops.sparse_flash_attention import sparse_flash_attention
from fsdp_turbo.ops.vision_flash_attention import vision_flash_attention
from fsdp_turbo.utils.log import print_rank

from .configuration_longcat25 import LongCatConfig

logger = logging.getLogger(__name__)


class Float32Linear(nn.Linear):
    """Keep sensitive projections in FP32 under reduced-precision FSDP."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Upcast low-precision operands while retaining the Linear module interface."""
        dtype = torch.float32 if inputs.dtype in (torch.float16, torch.bfloat16) else inputs.dtype
        bias = self.bias.to(dtype) if self.bias is not None else None
        return F.linear(inputs.to(dtype), self.weight.to(dtype), bias)


class LongCatRMSNorm(nn.RMSNorm):
    """Apply the token-major RMSNorm or residual-add RMSNorm used in prefill."""

    def forward(
        self, hidden_states: torch.Tensor, weight_scale: float | None = None, *, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Use the same token-major normalization and residual rounding as prefill."""
        flat = hidden_states.reshape(-1, hidden_states.size(-1)).contiguous()
        weight = self.weight if weight_scale is None else self.weight * weight_scale
        if residual is None:
            return rms_norm(flat, weight, self.eps).view_as(hidden_states)
        output, summed = add_rms_norm(flat, residual.reshape_as(flat).contiguous(), weight, self.eps)
        return output.view_as(hidden_states), summed.view_as(hidden_states)


def _language_norm(config, width):
    return LongCatRMSNorm(width, eps=config.rms_norm_eps)


def _yarn_mscale(factor, magnitude):
    return 1.0 + 0.1 * magnitude * math.log(factor) if factor > 1.0 else 1.0


class _RotaryCoefficients:
    def __init__(self, config):
        self.dim = config.qk_rope_head_dim
        self.theta = config.rope_theta
        scaling = config.rope_scaling or {}
        self.factor = scaling.get("factor", 1.0)
        self.mscale_all_dim = _yarn_mscale(self.factor, scaling.get("mscale_all_dim", 0.0))
        self.rotary_mscale = _yarn_mscale(self.factor, scaling.get("mscale", 1.0)) / self.mscale_all_dim
        self.extrapolation = scaling.get("extrapolation_factor", 1.0)
        self.attention_factor = scaling.get("attn_factor", 1.0)
        if self.factor != 1.0:
            context = scaling["original_max_position_embeddings"]
            beta_fast = scaling.get("beta_fast", 32.0)
            beta_slow = scaling.get("beta_slow", 1.0)
            self.low = max(0, math.floor(self._correction_index(context, beta_fast)))
            self.high = min(self.dim - 1, math.ceil(self._correction_index(context, beta_slow)))

    def _correction_index(self, context, rotations):
        return self.dim * math.log(context / (2 * math.pi * rotations)) / (2 * math.log(self.theta))

    def __call__(self, position_ids, dtype=torch.float32):
        channels = torch.arange(self.dim // 2, device=position_ids.device, dtype=torch.float32)
        powers = self.theta ** (2 * channels / self.dim)
        frequency = 1.0 / powers
        scale = self.rotary_mscale
        if self.factor != 1.0:
            width = self.high - self.low or 0.001
            extrapolation = (1 - ((channels - self.low) / width).clamp(0, 1)) * self.extrapolation
            frequency = (1.0 / (self.factor * powers)) * (1 - extrapolation) + frequency * extrapolation
            scale *= self.attention_factor
        angles = position_ids.float().unsqueeze(-1) * frequency
        return (angles.cos() * scale).to(dtype), (angles.sin() * scale).to(dtype)


def _rotary(x, cos, sin):
    left, right = x.float()[..., ::2], x.float()[..., 1::2]
    cos, sin = cos.float(), sin.float()
    # LongCat rotates adjacent pairs and stores the two components in separate halves.
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1).to(x.dtype)


def _document_lengths(segments):
    """Keep each packed document's physical shape across all draft depths."""
    starts = F.pad(segments[:, 1:] != segments[:, :-1], (1, 0), value=True)
    rows = [[] for _ in range(segments.size(0))]
    for batch, position in starts.nonzero().tolist():
        rows[batch].append(position)
    return tuple(tuple(b - a for a, b in zip(row, row[1:] + [segments.size(1)])) for row in rows)


class LSAIndexer(nn.Module):
    """Select causal keys, giving sink and local tokens priority within each document."""

    def __init__(self, config: "LongCatConfig") -> None:
        super().__init__()
        self.head_count = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.topk = config.index_topk
        self.sink_tokens = config.index_init_tokens
        self.local_tokens = config.index_local_tokens
        self.wq_b = nn.Linear(config.q_lora_rank, self.head_count * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.weights_proj = Float32Linear(config.hidden_size, self.head_count, bias=False)
        self.requires_grad_(False)

    @torch.no_grad()
    def forward(self, hidden, latent, cos, sin):
        tokens = hidden.size(0)
        query = self.wq_b(latent).view(tokens, self.head_count, self.head_dim)
        key = rms_norm(self.wk(hidden).float(), self.k_norm.weight.float(), self.k_norm.eps)
        key = key.to(hidden.dtype).unsqueeze(1)
        query_rot, query_plain = query.split((self.rope_dim, self.head_dim - self.rope_dim), dim=-1)
        key_rot, key_plain = key.split((self.rope_dim, self.head_dim - self.rope_dim), dim=-1)
        query = torch.cat((_rotary(query_rot, cos, sin), query_plain), dim=-1).transpose(0, 1).float()
        key = torch.cat((_rotary(key_rot, cos, sin), key_plain), dim=-1).squeeze(1).T.float()
        weights = self.weights_proj(hidden).to(hidden.dtype).T.unsqueeze(-1).float()
        positions = torch.arange(tokens, device=hidden.device)
        selected = []
        for start in range(0, tokens, 256):
            rows = slice(start, start + 256)
            scores = ((query[:, rows] @ key).relu_() * weights[:, rows]).sum(0)
            distance = positions[rows, None] - positions[None, :]
            fixed = (positions[None, :] < self.sink_tokens) | (distance < self.local_tokens)
            fixed &= positions[rows, None] + 1 > self.sink_tokens + self.local_tokens
            scores.masked_fill_(fixed, torch.finfo(scores.dtype).max / 2).masked_fill_(distance < 0, -torch.inf)
            values, ids = scores.sort(dim=-1, descending=True, stable=True)
            ids = ids[:, : self.topk].masked_fill(values[:, : self.topk].isneginf(), -1)
            selected.append(F.pad(ids.int(), (0, self.topk - ids.size(1)), value=-1))
        return torch.cat(selected)


class LongCatAttention(nn.Module):
    """Multi-head latent attention with a document-local sparse key selection."""

    def __init__(self, config: LongCatConfig, *, has_indexer: bool) -> None:
        super().__init__()
        self.head_count = config.num_attention_heads
        self.qk_nope_dim = config.qk_nope_head_dim
        self.qk_rope_dim = config.qk_rope_head_dim
        self.qk_dim = self.qk_nope_dim + self.qk_rope_dim
        self.value_dim = config.v_head_dim
        self.kv_rank = config.kv_lora_rank
        self.rotary = _RotaryCoefficients(config)
        self.scale = self.qk_dim**-0.5 * self.rotary.mscale_all_dim**2
        self.q_scale = math.sqrt(config.hidden_size / config.q_lora_rank) if config.mla_scale_q_lora else 1.0
        self.kv_scale = math.sqrt(config.hidden_size / config.kv_lora_rank) if config.mla_scale_kv_lora else 1.0

        self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=False)
        self.q_a_layernorm = _language_norm(config, config.q_lora_rank)
        self.q_b_proj = nn.Linear(config.q_lora_rank, self.head_count * self.qk_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(config.hidden_size, self.kv_rank + self.qk_rope_dim, bias=False)
        self.kv_a_layernorm = _language_norm(config, self.kv_rank)
        self.kv_b_proj = nn.Linear(self.kv_rank, self.head_count * (self.qk_nope_dim + self.value_dim), bias=False)
        self.o_proj = nn.Linear(self.head_count * self.value_dim, config.hidden_size, bias=False)
        self.indexer = LSAIndexer(config) if has_indexer else None
        self.cp_group = None

    def configure_context_parallel(self, group: dist.ProcessGroup) -> None:
        """Bind the Ulysses group used to exchange sequence and attention heads."""
        size = dist.get_world_size(group)
        if self.head_count % size:
            raise ValueError("LongCat attention heads must be divisible by the Ulysses group size.")
        self.cp_group = group if size > 1 else None

    def _prefill(self, hidden, positions, indices):
        x = hidden.squeeze(0)
        tokens = x.size(0)
        cos, sin = (table.reshape(tokens, 1, -1) for table in self.rotary(positions, x.dtype))
        latent = self.q_a_layernorm(self.q_a_proj(x))
        kv_projection = nz_linear(x, self.kv_a_proj_with_mqa.weight)
        kv, key_rope = kv_projection.split((self.kv_rank, self.qk_rope_dim), dim=-1)
        kv = self.kv_a_layernorm(kv, self.kv_scale).unsqueeze(1)
        key_rope = _rotary(key_rope.unsqueeze(1), cos, sin)
        if indices is None:
            indices = self.indexer(x, latent, cos, sin)
        query = self.q_b_proj(latent * self.q_scale).view(tokens, self.head_count, self.qk_dim)
        plain, rope = query.split((self.qk_nope_dim, self.qk_rope_dim), dim=-1)
        weights = self.kv_b_proj.weight.unflatten(0, (self.head_count, -1))
        key_weight, value_weight = weights.split((self.qk_nope_dim, self.value_dim), dim=1)
        absorbed = torch.bmm(plain.transpose(0, 1), key_weight.contiguous()).transpose(0, 1)
        attended = sparse_flash_attention(
            absorbed,
            kv,
            kv,
            indices,
            self.scale,
            self.qk_rope_dim,
            _rotary(rope, cos, sin),
            key_rope,
            cu_seqlens=positions.new_tensor([0, tokens], dtype=torch.int32),
        )
        values = torch.bmm(attended.transpose(0, 1), value_weight.transpose(1, 2).contiguous())
        return self.o_proj(values.transpose(0, 1).contiguous().view(tokens, -1)).unsqueeze(0), indices

    def forward(self, hidden_states, position_ids, documents, indices=None):
        if self.cp_group is None:
            outputs, selections = [], []
            for batch, lengths in enumerate(documents):
                values, selected = [], []
                for start, end in pairwise(accumulate(lengths, initial=0)):
                    keys = None if indices is None else indices[batch, start:end]
                    out, ids = self._prefill(
                        hidden_states[batch : batch + 1, start:end],
                        position_ids[batch, start:end],
                        keys,
                    )
                    values.append(out.squeeze(0))
                    selected.append(ids)
                outputs.append(torch.cat(values))
                selections.append(torch.cat(selected))
            return torch.stack(outputs), torch.stack(selections)
        return self._ulysses(hidden_states, position_ids, documents, indices)

    def _ulysses(self, hidden_states, position_ids, documents, indices):
        cp_group = self.cp_group
        padded_length = hidden_states.size(1) * dist.get_world_size(cp_group)
        positions = pad_tensor_to_length(position_ids, 1, padded_length)
        local_positions = split_tensor_to_group(positions, cp_group)
        cos, sin = self.rotary(local_positions, hidden_states.dtype)
        query_latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
        if indices is None:
            with torch.no_grad():
                x = gather_forward_split_backward(hidden_states, cp_group, dim=1, grad_scale=None)
                latent = gather_forward_split_backward(query_latent, cp_group, dim=1, grad_scale=None)
                selected = []
                for batch, lengths in enumerate(documents):
                    parts = []
                    for start, end in pairwise(accumulate(lengths, initial=0)):
                        pos = position_ids[batch, start:end, None]
                        c, s = self.rotary(pos, hidden_states.dtype)
                        parts.append(self.indexer(x[batch, start:end], latent[batch, start:end], c, s))
                    selected.append(torch.cat(parts))
                indices = torch.stack(selected)
        query = self.q_b_proj(query_latent * self.q_scale).unflatten(-1, (self.head_count, self.qk_dim))
        query_plain, query_rotary = query.split((self.qk_nope_dim, self.qk_rope_dim), dim=-1)
        kv_latent, key_rotary = nz_linear(hidden_states, self.kv_a_proj_with_mqa.weight).split(
            (self.kv_rank, self.qk_rope_dim), dim=-1
        )
        kv_latent = self.kv_a_layernorm(kv_latent, self.kv_scale)
        query_rotary = _rotary(query_rotary, cos.unsqueeze(-2), sin.unsqueeze(-2))
        key_rotary = _rotary(key_rotary, cos, sin)
        # Apply the key projection to Q and the value projection after attention,
        # preserving the BF16 projection boundaries used by inference.
        weights = self.kv_b_proj.weight.unflatten(0, (self.head_count, -1))
        key_weight, value_weight = weights.split((self.qk_nope_dim, self.value_dim), dim=1)
        query_plain = query_plain.transpose(1, 2) @ key_weight
        query = torch.cat((query_plain, query_rotary.transpose(1, 2)), dim=-1)
        key = torch.cat((kv_latent, key_rotary), dim=-1).unsqueeze(1)
        query = ulysses_all_to_all(query, cp_group, scatter_dim=1, gather_dim=2).transpose(1, 2)
        key = kv_all_gather_forward_reduce_scatter_backward(key, cp_group, dim=2).transpose(1, 2)
        outputs = []
        for batch, lengths in enumerate(documents):
            parts = []
            for start, end in pairwise(accumulate(lengths, initial=0)):
                q, qr = query[batch, start:end].split((self.kv_rank, self.qk_rope_dim), dim=-1)
                kv, kr = key[batch, start:end].split((self.kv_rank, self.qk_rope_dim), dim=-1)
                parts.append(
                    sparse_flash_attention(
                        q,
                        kv,
                        kv,
                        indices[batch, start:end],
                        self.scale,
                        self.qk_rope_dim,
                        qr,
                        kr,
                        cu_seqlens=position_ids.new_tensor([0, end - start], dtype=torch.int32),
                    )
                )
            outputs.append(F.pad(torch.cat(parts), (0, 0, 0, 0, 0, padded_length - sum(lengths))))
        output = ulysses_all_to_all(torch.stack(outputs).transpose(1, 2), cp_group, scatter_dim=2, gather_dim=1)
        output = output @ value_weight.transpose(-1, -2)
        return self.o_proj(output.transpose(1, 2).flatten(-2)), indices


def _ngram_hash(
    tokens: torch.Tensor,
    segments: torch.Tensor,
    vocab_size: int,
    eos: int,
    moduli: tuple[int, ...],
    split_count: int,
    neighbor_count: int,
):
    """Yield one table's integer hash IDs at a time without stacking the eager outputs."""
    history = [tokens]
    active = segments >= 0
    for distance in range(1, min(neighbor_count, tokens.shape[1])):
        previous = F.pad(tokens[:, :-distance], (distance, 0), value=0)
        document = F.pad(segments[:, :-distance], (distance, 0), value=-1)
        active = active & (segments == document) & (previous != eos)
        history.append(previous.masked_fill(~active, 0))
    history.extend(torch.zeros_like(tokens) for _ in range(neighbor_count - len(history)))
    for table, modulus in enumerate(moduli):
        order = 2 + table // split_count
        terms = (ids * pow(vocab_size, distance, modulus) for distance, ids in enumerate(history[:order]))
        yield sum(terms).remainder(modulus)


class LongCatOverEmbedding(nn.Module):
    """Add causal hashed n-gram features to the base token embeddings."""

    def __init__(self, config: LongCatConfig) -> None:
        super().__init__()
        self.vocab_size = config.vocab_size
        self.eos_token_id = config.eos_token_id
        self.neighbor_count = config.oe_neighbor_num
        self.split_count = config.oe_split_num
        self.table_count = (self.neighbor_count - 1) * self.split_count
        self.ignore_start, self.ignore_end = map(int, config.oe_ignore_tokens.split(":"))
        base_size = int(config.vocab_size * config.oe_vocab_size_ratio)
        self.table_sizes = tuple(base_size + 2 * index + 1 for index in range(self.table_count))
        feature_size = config.hidden_size // self.table_count
        self.table_offsets = tuple(accumulate(self.table_sizes, initial=0))[:-1]
        self.ngram_embedding = nn.Embedding(sum(self.table_sizes), feature_size)
        self.projections = nn.ModuleList(
            nn.Linear(feature_size, config.hidden_size, bias=False) for _ in self.table_sizes
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        embeddings: torch.Tensor,
        segment_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Average the base embedding with projected n-grams from the same document."""
        ignore = (input_ids >= self.ignore_start) & (input_ids < self.ignore_end)
        history_ids = input_ids.masked_fill(ignore, self.eos_token_id)
        hashes = _ngram_hash(
            history_ids,
            segment_ids,
            self.vocab_size,
            self.eos_token_id,
            self.table_sizes,
            self.split_count,
            self.neighbor_count,
        )
        indices = torch.stack([ids.long() + offset for ids, offset in zip(hashes, self.table_offsets, strict=True)])
        features = self.ngram_embedding(indices).flatten(1, 2)
        scale = self.table_count + 1
        # SGLang rounds the scaled projection weights before the matrix product.
        weights = torch.stack([projection.weight.T for projection in self.projections]) / scale
        projected = [torch.bmm(chunk, weights).sum(0) for chunk in features.chunk(4, dim=1)]
        result = embeddings / scale + torch.cat(projected).view_as(embeddings)
        return torch.where(ignore.unsqueeze(-1), embeddings, result)


class LongCatMLP(nn.Module):
    """Apply the dense SwiGLU feed-forward branch."""

    def __init__(self, config: LongCatConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.ffn_hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.ffn_hidden_size, bias=False)
        self.down_proj = nn.Linear(config.ffn_hidden_size, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project, gate and return a dense FFN contribution."""
        gate_up = F.linear(hidden_states, torch.cat((self.gate_proj.weight, self.up_proj.weight)))
        return self.down_proj(swiglu(gate_up))


class LongCatExperts(nn.Module):
    """SwiGLU experts using the packed weight layout accepted by FSDPTurbo EP."""

    def __init__(self, config: LongCatConfig) -> None:
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.hidden_size = config.hidden_size
        self.act_fn = F.silu
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * config.expert_ffn_hidden_size, self.hidden_size)
        )
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, config.expert_ffn_hidden_size))

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        """Apply the same local kernels used by the parallel expert dispatcher."""
        counts = torch.bincount(top_k_index.flatten().long(), minlength=self.num_experts)
        packed, rows = permute(hidden_states, top_k_index)
        activated = swiglu(grouped_matmul(packed, counts, self.gate_up_proj))
        values = grouped_matmul(activated, counts, self.down_proj)
        return unpermute(values, rows, top_k_weights)


class LongCatMoE(nn.Module):
    """Route to learned and identity experts with the checkpoint router bias."""

    def __init__(self, config: LongCatConfig):
        super().__init__()
        self.experts = LongCatExperts(config)
        self.router = Float32Linear(config.hidden_size, config.n_routed_experts + config.zero_expert_num, bias=False)
        self.register_buffer("router_bias", torch.zeros(self.router.out_features))
        self.topk = config.moe_topk
        self.scaling = config.routed_scaling_factor

    def forward(self, hidden_states, documents):
        """Compute router logits per document at its original length when CP is disabled.

        With Ulysses CP, project each batch item's contiguous rank-local shard in one call.
        """
        flat = hidden_states.flatten(0, 1)
        logits = torch.cat(
            [self.router(doc) for batch, lengths in enumerate(documents) for doc in hidden_states[batch].split(lengths)]
        )
        weights, selected = moe_topk_softmax(logits, self.router_bias, self.topk, self.scaling)
        is_identity = selected >= self.experts.num_experts
        weights = weights.to(flat.dtype)
        identity = (weights * is_identity).sum(-1, keepdim=True)
        output = self.experts(flat, selected.masked_fill(is_identity, 0), weights.masked_fill(is_identity, 0))
        return (output + flat * identity).view_as(hidden_states)


class LongCatShortcutBlock(nn.Module):
    """Share sparse indices across two attention stages and one shortcut MoE."""

    def __init__(self, config: LongCatConfig) -> None:
        super().__init__()
        self.attentions = nn.ModuleList(LongCatAttention(config, has_indexer=first) for first in (True, False))
        self.input_norms = nn.ModuleList(_language_norm(config, config.hidden_size) for _ in range(2))
        self.post_attn_norms = nn.ModuleList(_language_norm(config, config.hidden_size) for _ in range(2))
        self.mlps = nn.ModuleList(LongCatMLP(config) for _ in range(2))
        self.moe = LongCatMoE(config)

    def forward(self, hidden, positions, documents):
        attention, indices = self.attentions[0](self.input_norms[0](hidden), positions, documents)
        shortcut, residual = self.post_attn_norms[0](attention, residual=hidden)
        normalized, residual = self.input_norms[1](self.mlps[0](shortcut), residual=residual)
        attention, _ = self.attentions[1](normalized, positions, documents, indices)
        normalized, residual = self.post_attn_norms[1](attention, residual=residual)
        router_documents = documents
        if self.attentions[0].cp_group is not None:
            # The router consumes only this Ulysses rank's contiguous sequence shard.
            router_documents = [(shortcut.size(1),)] * shortcut.size(0)
        return residual + (self.moe(shortcut, router_documents) + self.mlps[1](normalized))


class LongCatMTPBlock(nn.Module):
    """Shared draft block used at every prediction depth in the official checkpoint."""

    def __init__(self, config: LongCatConfig):
        super().__init__()
        self.embed_norm = _language_norm(config, config.hidden_size)
        self.hidden_norm = _language_norm(config, config.hidden_size)
        self.eh_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self.input_norm = _language_norm(config, config.hidden_size)
        self.attention = LongCatAttention(config, has_indexer=True)
        self.post_attn_norm = _language_norm(config, config.hidden_size)
        self.mlp = LongCatMLP(config)
        self.output_norm = _language_norm(config, config.hidden_size)

    def forward(self, hidden, embeddings, positions, documents, indices):
        hidden = self.eh_proj(torch.cat((self.embed_norm(embeddings), self.hidden_norm(hidden)), dim=-1))
        attention, indices = self.attention(self.input_norm(hidden), positions, documents, indices)
        normalized, residual = self.post_attn_norm(attention, residual=hidden)
        output, _ = self.output_norm(self.mlp(normalized), residual=residual)
        return output, indices


class LongCatBackbone(nn.Module):
    """LongCat decoder and next-token projection."""

    def __init__(self, config: LongCatConfig) -> None:
        super().__init__()
        self.encoder_layers = nn.ModuleList(LongCatShortcutBlock(config) for _ in range(config.num_layers))
        self.norm = _language_norm(config, config.hidden_size)
        self.mtp_layers = nn.ModuleList([LongCatMTPBlock(config)] if config.mtp_num_layers else [])
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, hidden, positions, documents):
        for block in self.encoder_layers:
            hidden = block(hidden, positions, documents)
        return self.norm(hidden)


class LongCatLanguageModel(nn.Module):
    """Embed token IDs, add learned n-gram features and decode."""

    def __init__(self, config: LongCatConfig) -> None:
        super().__init__()
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.tokenizer = LongCatOverEmbedding(config)
        self.backbone = LongCatBackbone(config)

    def forward(self, ids, segments, *, return_embeddings=False):
        embeddings = self.embedding(ids)
        hidden = self.tokenizer(ids, embeddings, segments)
        return (embeddings, hidden) if return_embeddings else hidden


class LongCatVisualTokenizer(nn.Module):
    """Convert frozen visual features to discrete residual codes."""

    def __init__(
        self,
        feature_size: int,
        quantizer_config: dict,
    ) -> None:
        super().__init__()
        self.depth = quantizer_config["depth"]
        codebook_size = quantizer_config["codebook_size"]
        codebook_dim = quantizer_config["codebook_dim"]
        if quantizer_config["quant_conv"]:
            self.quant_conv = nn.Sequential(
                nn.LayerNorm(feature_size),
                nn.Linear(feature_size, feature_size),
                nn.GELU(),
                nn.Linear(feature_size, codebook_dim),
            )
        else:
            if feature_size != codebook_dim:
                raise ValueError("The ViT output and RVQ codebook dimensions must match without quant_conv.")
            self.quant_conv = nn.Identity()
        shared = quantizer_config["shared_codebook"]
        self.codebooks = nn.ModuleList(
            nn.Embedding(codebook_size, codebook_dim) for _ in range(1 if shared else self.depth)
        )

    @torch.no_grad()
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Quantize each residual with its nearest codebook vector in FP32."""
        residual = self.quant_conv(features).float()
        codes = []
        with torch.autocast(device_type=residual.device.type, enabled=False):
            for level in range(self.depth):
                codebook = self.codebooks[min(level, len(self.codebooks) - 1)].weight.float()
                distances = (
                    residual.square().sum(-1, keepdim=True) + codebook.square().sum(-1) - (2 * residual) @ codebook.T
                )
                ids = distances.argmin(-1)
                codes.append(ids)
                residual = residual - codebook[ids]
        return torch.stack(codes, dim=-1)


class _VisionRMSNorm(Qwen2_5_VLRMSNorm):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return rms_norm(hidden_states, self.weight, self.variance_epsilon)


class _VisionAttention(Qwen2_5_VLVisionAttention):
    """Apply bidirectional attention to isolated windows in the image."""

    def forward(self, hidden_states, cu_seqlens, position_embeddings, **kwargs):
        tokens = hidden_states.size(0)
        qkv = F.linear(hidden_states, self.qkv.weight) + self.qkv.bias
        q, k, v = qkv.view(tokens, 3, self.num_heads, self.head_dim).unbind(1)
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        lengths = cu_seqlens.diff()
        window = torch.arange(lengths.numel(), device=q.device).repeat_interleave(lengths.long(), output_size=tokens)
        output = vision_flash_attention(q[None], k[None], v[None], attention_mask=window[:, None] == window[None, :])
        return F.linear(output.reshape_as(hidden_states), self.proj.weight) + self.proj.bias


class _VisionBlock(Qwen2_5_VLVisionBlock):
    def __init__(self, config):
        super().__init__(config)
        self.attn = _VisionAttention(config)
        self.norm1 = _VisionRMSNorm(config.hidden_size, eps=self.norm1.variance_epsilon)
        self.norm2 = _VisionRMSNorm(config.hidden_size, eps=self.norm2.variance_epsilon)


class _FP32VisionRotary(Qwen2_5_VLVisionRotaryEmbedding):
    @torch.no_grad()
    def forward(self, x, position_ids=None):
        if position_ids is None:
            # Transformers 5.16 asks for a frequency table, before indexing the grid.
            device = self.inv_freq.device
            powers = torch.arange(0, self.dim, 2, dtype=torch.float32, device=device) / self.dim
            positions = torch.arange(x, dtype=torch.float32, device=device)
            return torch.outer(positions, 1.0 / (self.theta**powers))
        with torch.device(x.device):
            inverse, scale = self.compute_axial_rope_parameters(self.config, device=x.device)
        freqs = position_ids[..., None].float() * inverse
        return (
            self.recomposition_frequencies(freqs.cos() * scale),
            self.recomposition_frequencies(freqs.sin() * scale),
        )


class LongCatVisionModel(Qwen2_5_VisionTransformerPretrainedModel):
    """Encode image patches and tokenize them with the published RVQ stack."""

    def __init__(self, config: LongCatConfig) -> None:
        visual, quantizer = config.visual_config, config.visual_quantizer_config
        if not visual or not quantizer:
            raise ValueError("Online LongCat requires visual_config and visual_quantizer_config in its model JSON.")
        if config.visual_codebook_sizes != (quantizer["codebook_size"],) * quantizer["depth"]:
            raise ValueError("Online RVQ and the decoder visual embedding must use the same codebook sizes.")
        fields = (
            "depth",
            "hidden_size",
            "intermediate_size",
            "num_heads",
            "patch_size",
            "temporal_patch_size",
            "in_channels",
            "spatial_merge_size",
            "out_hidden_size",
            "fullatt_block_indexes",
            "window_size",
        )
        vision_config = Qwen2_5_VLVisionConfig(**{name: visual[name] for name in fields})
        vision_config._attn_implementation = "eager"
        super().__init__(vision_config)
        self.merger.ln_q = _VisionRMSNorm(vision_config.hidden_size, eps=self.merger.ln_q.variance_epsilon)
        self.embedding = self._modules.pop("patch_embed")
        del self.blocks
        self.encoder_layers = nn.ModuleList(_VisionBlock(vision_config) for _ in range(vision_config.depth))
        self.rotary_pos_emb = _FP32VisionRotary(vision_config)
        if self.rotary_pos_emb.inv_freq.is_meta:
            self.reset_vision_rotary(torch.device("cpu"))
        self.patch_width = vision_config.in_channels * vision_config.temporal_patch_size * vision_config.patch_size**2
        self.tokenizer = LongCatVisualTokenizer(vision_config.out_hidden_size, quantizer)
        self.requires_grad_(False)

    @property
    def patch_embed(self) -> torch.nn.Module:
        """Expose the patch embedding under the inherited vision interface."""
        # Qwen's inherited forward uses this name.
        return self.embedding

    @property
    def blocks(self) -> torch.nn.ModuleList:
        """Expose the encoder blocks under the inherited vision interface."""
        return self.encoder_layers

    def reset_vision_rotary(self, device: torch.device | None = None) -> None:
        """Restore the nonpersistent rotary buffers after meta materialization."""
        rotary = self.rotary_pos_emb
        device = rotary.inv_freq.device if device is None else device
        if hasattr(rotary, "compute_axial_rope_parameters"):
            with torch.device(device):
                frequencies, _ = rotary.compute_axial_rope_parameters(rotary.config, device=device)
            rotary.original_inv_freq = frequencies.clone()
        else:
            # Transformers 5.16 stores theta and the spatial head dimension directly.
            positions = torch.arange(0, rotary.dim, 2, dtype=torch.float32, device=device)
            frequencies = 1 / rotary.theta ** (positions / rotary.dim)
        rotary.inv_freq = frequencies

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """Encode image patches in window order and return RVQ IDs in raster order."""
        # Match the inference encoder's trailing merge cell. Encode each image
        # independently so its codes do not depend on its training pack.
        merge = self.spatial_merge_size
        dummy_patches = pixel_values.new_zeros((merge**2, self.patch_width))
        dummy_grid = grid_thw.new_tensor([[1, merge, merge]])
        lengths = grid_thw.prod(dim=-1).tolist()
        codes = []
        for patches, grid in zip(pixel_values.split(lengths), grid_thw.split(1), strict=True):
            padded = torch.cat((patches, dummy_patches))
            features = super().forward(padded, grid_thw=torch.cat((grid, dummy_grid))).pooler_output
            codes.append(self.tokenizer(features)[:-1])
        return torch.cat(codes)


class LongCatVisualEmbedding(nn.Module):
    """Embed discrete visual tokens and replace their aligned text embeddings."""

    def __init__(self, config: "LongCatConfig") -> None:
        super().__init__()
        hidden_size = config.hidden_size
        intermediate_size = config.visual_intermediate_size
        self.embedding_layers = nn.ModuleList(
            nn.Embedding(codebook_size, hidden_size) for codebook_size in config.visual_codebook_sizes
        )
        self.post_attention_layernorm = nn.LayerNorm(hidden_size, eps=config.rms_norm_eps)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, inputs: torch.Tensor, rows: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """Replace image placeholder embeddings with projected visual codes."""
        embedding = sum(table(codes[:, level]) for level, table in enumerate(self.embedding_layers))
        norm = self.post_attention_layernorm(embedding)
        gate = self.gate_proj(norm)
        activated = F.silu(gate.float()) * self.up_proj(norm).float()
        visual = embedding + self.down_proj(activated.to(gate.dtype))
        return inputs.flatten(0, 1).index_copy(0, rows, visual.to(inputs.dtype)).view_as(inputs)


class LongCatForCausalLM(PreTrainedModel):
    """LongCat-2.5 training model consuming text and original images."""

    config_class = LongCatConfig
    base_model_prefix = "language_model"
    _tied_weights_keys = {"language_model.backbone.lm_head.weight": "language_model.embedding.weight"}
    _no_split_modules = ["LongCatShortcutBlock", "LongCatMTPBlock"]
    context_parallel_loss_types = ("raw",)

    def __init__(self, config: LongCatConfig) -> None:
        if config.mtp_num_layers:
            print_rank(
                logger.warning,
                "LongCat 2.5 training does not yet support MTP. "
                f"Requested mtp_num_layers={config.mtp_num_layers}. "
                "Switched to no MTP (mtp_num_layers=0).",
            )
            config.mtp_num_layers = 0
        super().__init__(config)
        self.vision_model = LongCatVisionModel(config) if config.visual_config else None
        self.mm_projector = LongCatVisualEmbedding(config)
        self.language_model = LongCatLanguageModel(config)
        self.cp_group = None
        self.post_init()

    def configure_context_parallel(self, *, cp_group: dist.ProcessGroup, ulysses_group: dist.ProcessGroup) -> None:
        """Bind Ulysses CP to the language attention layers."""
        if cp_group is None or ulysses_group is None:
            raise ValueError("LongCat CP requires explicit CP and Ulysses process groups.")
        size = dist.get_world_size(cp_group)
        if dist.get_world_size(ulysses_group) != size:
            raise ValueError("The LongCat CP and Ulysses group sizes must match.")
        if self.config.num_attention_heads % size:
            raise ValueError("LongCat attention heads must be divisible by the Ulysses group size.")
        for module in self.modules():
            if isinstance(module, LongCatAttention):
                module.configure_context_parallel(ulysses_group)
        self.cp_group = cp_group if size > 1 else None

    def get_input_embeddings(self) -> nn.Embedding:
        """Return the base token embedding table."""
        return self.language_model.embedding

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        """Replace the base token embedding table."""
        self.language_model.embedding = value

    def get_output_embeddings(self) -> nn.Linear:
        """Return the vocabulary projection shared by all prediction depths."""
        return self.language_model.backbone.lm_head

    def set_output_embeddings(self, value: nn.Linear) -> None:
        """Replace the vocabulary projection."""
        self.language_model.backbone.lm_head = value

    @torch.no_grad()
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv3d)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.LayerNorm, nn.RMSNorm, Qwen2_5_VLRMSNorm)):
            nn.init.ones_(module.weight)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, LongCatExperts):
            nn.init.normal_(module.gate_up_proj, mean=0.0, std=self.config.initializer_range)
            nn.init.normal_(module.down_proj, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, LongCatMoE):
            nn.init.zeros_(module.router_bias)
        elif isinstance(module, LongCatVisionModel):
            module.reset_vision_rotary()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        image_token_indices: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> CausalLMOutput:
        """Return the causal LM loss with labels or vocabulary logits without labels.

        Under context parallelism, logits cover the rank-local sequence shard including any padding.
        Passing use_cache=True raises ValueError because training requires the full input sequence.
        """
        if use_cache:
            raise ValueError("LongCat training requires a full sequence without a KV cache.")
        if segment_ids is None:
            segment_ids = torch.zeros_like(input_ids) if attention_mask is None else attention_mask.long() - 1
        if position_ids is None:
            positions = torch.arange(input_ids.shape[1], device=input_ids.device).expand_as(input_ids)
            boundary = F.pad(segment_ids[:, 1:] != segment_ids[:, :-1], (1, 0), value=True)
            starts = torch.where(boundary, positions, 0).cummax(dim=1).values
            position_ids = positions - starts

        run_mtp = labels is not None and self.config.mtp_num_layers > 0
        if run_mtp:
            embeddings, hidden = self.language_model(input_ids, segment_ids, return_embeddings=True)
        else:
            hidden = self.language_model(input_ids, segment_ids)
        if pixel_values is not None:
            if image_grid_thw is None or image_token_indices is None or self.vision_model is None:
                raise ValueError("Online images require a vision configuration, grids and placeholder indices.")
            if image_grid_thw.shape[0]:
                codes = self.vision_model(pixel_values, image_grid_thw)
                if image_token_indices.numel() == 0:
                    # The collator supplied a dummy image for a text-only rank.
                    codes = codes[:0]
            else:
                # Keep FSDP collective order identical on text-only and image ranks.
                merge = self.vision_model.spatial_merge_size
                dummy = pixel_values.new_zeros((merge**2, self.vision_model.patch_width))
                grid = image_grid_thw.new_tensor([[1, merge, merge]])
                codes = self.vision_model(dummy, grid)[:0]
            hidden = self.mm_projector(hidden, image_token_indices, codes)

        partition = None
        if self.cp_group is not None:
            partition = SequencePartitionPlan(
                input_ids.size(1), dist.get_world_size(self.cp_group), dist.get_rank(self.cp_group)
            )
            hidden = partition.pad_and_shard_tensor(hidden)
        backbone = self.language_model.backbone
        documents = _document_lengths(segment_ids)
        hidden = backbone(hidden, position_ids, documents)
        if labels is None:
            return CausalLMOutput(logits=backbone.lm_head(hidden))

        loss = self._prediction_loss(hidden, labels, segment_ids, 1, partition)
        if run_mtp:
            indices = None
            draft_losses = []
            for depth in range(1, self.config.mtp_num_layers + 1):
                shift = min(depth, input_ids.size(1))
                valid = self._future_in_document(segment_ids, shift)
                future = F.pad(embeddings[:, shift:], (0, 0, 0, shift)).masked_fill(~valid.unsqueeze(-1), 0)
                if partition is not None:
                    future = partition.pad_and_shard_tensor(future)
                hidden, indices = backbone.mtp_layers[0](hidden, future, position_ids, documents, indices)
                draft_losses.append(self._prediction_loss(hidden, labels, segment_ids, depth + 1, partition))
            loss = loss + self.config.mtp_loss_weight * torch.stack(draft_losses).mean()
        return CausalLMOutput(loss=loss)

    @staticmethod
    def _future_in_document(segments, shift):
        future = F.pad(segments[:, shift:], (0, shift), value=-1)
        return segments.ge(0) & segments.eq(future)

    def _prediction_loss(self, hidden, labels, segments, offset, partition):
        """Mean cross entropy over valid targets at this prediction depth."""
        shift = min(offset, labels.size(1))
        targets = F.pad(labels[:, shift:], (0, shift), value=-100)
        targets = targets.masked_fill(~self._future_in_document(segments, shift), -100)
        count = targets.ne(-100).sum().clamp_min(1)
        if partition is not None:
            targets = partition.pad_and_shard_tensor(targets, pad_value=-100)
        rows = targets.ne(-100)
        logits = self.language_model.backbone.lm_head(hidden[rows])
        loss_sum = F.cross_entropy(logits.float(), targets[rows], reduction="sum") if logits.numel() else logits.sum()
        if partition is not None:
            loss_sum = cp_all_reduce_forward_backward(loss_sum, self.cp_group)
        return loss_sum / count

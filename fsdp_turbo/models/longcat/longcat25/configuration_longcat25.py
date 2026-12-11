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


from transformers import AutoConfig, CONFIG_MAPPING, PretrainedConfig


class LongCatConfig(PretrainedConfig):
    """Describe the LongCat-2.5 language and vision architecture."""

    model_type = "longcat25"
    processor_class = "LongCatProcessor"
    attribute_map = {"num_hidden_layers": "num_layers"}

    def __init__(
        self,
        vocab_size: int = 163840,
        hidden_size: int = 8192,
        num_layers: int = 38,
        num_attention_heads: int = 64,
        ffn_hidden_size: int = 12288,
        expert_ffn_hidden_size: int = 2048,
        n_routed_experts: int = 768,
        zero_expert_num: int = 128,
        moe_topk: int = 12,
        routed_scaling_factor: float = 9.0,
        q_lora_rank: int = 1536,
        kv_lora_rank: int = 512,
        qk_nope_head_dim: int = 128,
        qk_rope_head_dim: int = 64,
        v_head_dim: int = 128,
        mla_scale_q_lora: bool = True,
        mla_scale_kv_lora: bool = True,
        rms_norm_eps: float = 1e-5,
        max_position_embeddings: int = 524288,
        rope_theta: float = 1e6,
        rope_scaling: dict | None = None,
        index_n_heads: int = 32,
        index_head_dim: int = 128,
        index_topk: int = 2048,
        index_init_tokens: int = 16,
        index_local_tokens: int = 1024,
        attention_chunk_size: int = 128,
        oe_vocab_size_ratio: float = 100.567,
        oe_neighbor_num: int = 5,
        oe_split_num: int = 4,
        oe_ignore_tokens: str = "199:224",
        visual_codebook_sizes: tuple[int, ...] | list[int] | None = None,
        visual_intermediate_size: int | None = None,
        visual_config: dict | None = None,
        visual_quantizer_config: dict | None = None,
        mtp_num_layers: int = 3,
        mtp_loss_weight: float = 0.3,
        initializer_range: float = 0.02,
        tie_word_embeddings: bool = False,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        **kwargs,
    ) -> None:
        """Read published visual fields when legacy top-level overrides are omitted."""
        if visual_intermediate_size is None:
            visual_intermediate_size = (visual_config or {}).get("bridge_intermediate_size", 16384)
        if visual_codebook_sizes is None:
            quantizer = visual_quantizer_config or {}
            visual_codebook_sizes = quantizer.get("codebook_sizes")
            if visual_codebook_sizes is None:
                visual_codebook_sizes = (quantizer.get("codebook_size", 16384),) * quantizer.get("depth", 8)
        if not 0 < moe_topk <= n_routed_experts + zero_expert_num or n_routed_experts < 1:
            raise ValueError("moe_topk must fit the routed and identity expert pool")
        if min(index_init_tokens, index_local_tokens) < 0 or index_topk <= index_init_tokens + index_local_tokens:
            raise ValueError("index_topk must leave a budget for dynamic positions")
        if not 0 < qk_rope_head_dim <= index_head_dim or qk_rope_head_dim % 2:
            raise ValueError("the RoPE dimension must be even and fit an indexer head")
        if oe_neighbor_num < 2 or oe_split_num < 1 or (oe_neighbor_num - 1) * oe_split_num > hidden_size:
            raise ValueError("each over-embedding table needs at least one feature")
        if not visual_codebook_sizes or min(visual_codebook_sizes) < 1:
            raise ValueError("visual codebooks must be nonempty")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_attention_heads = num_attention_heads
        self.ffn_hidden_size = ffn_hidden_size
        self.expert_ffn_hidden_size = expert_ffn_hidden_size
        self.n_routed_experts = n_routed_experts
        self.zero_expert_num = zero_expert_num
        self.moe_topk = moe_topk
        self.routed_scaling_factor = routed_scaling_factor
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.mla_scale_q_lora = mla_scale_q_lora
        self.mla_scale_kv_lora = mla_scale_kv_lora
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_topk = index_topk
        self.index_init_tokens = index_init_tokens
        self.index_local_tokens = index_local_tokens
        self.attention_chunk_size = attention_chunk_size
        self.oe_vocab_size_ratio = oe_vocab_size_ratio
        self.oe_neighbor_num = oe_neighbor_num
        self.oe_split_num = oe_split_num
        self.oe_ignore_tokens = oe_ignore_tokens
        self.visual_codebook_sizes = tuple(visual_codebook_sizes)
        self.visual_intermediate_size = visual_intermediate_size
        self.visual_config = visual_config
        self.visual_quantizer_config = visual_quantizer_config
        if not isinstance(mtp_num_layers, int) or mtp_num_layers < 0 or mtp_loss_weight < 0:
            raise ValueError("MTP depth must be a nonnegative integer and its loss weight must be nonnegative.")
        self.mtp_num_layers = mtp_num_layers
        self.mtp_loss_weight = mtp_loss_weight
        self.initializer_range = initializer_range
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )


AutoConfig.register("longcat25", LongCatConfig, exist_ok=True)
for _model_type in ("pro_v", "longcat_25_mtp"):
    CONFIG_MAPPING.register(_model_type, LongCatConfig, exist_ok=True)

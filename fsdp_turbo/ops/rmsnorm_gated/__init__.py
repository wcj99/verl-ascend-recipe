"""Fused RMSNormGated operator for Qwen4 GDN."""

from .rmsnorm_gated_triton import rmsnorm_gated

__all__ = ["rmsnorm_gated"]

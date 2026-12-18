"""Opt-in inference primitives for static MOSS ConvRot blocks. No model or global compiler patches."""

from contextvars import ContextVar

import torch
from torch import Tensor


@torch.library.custom_op("moss_accel::int8_linear", mutates_args=())
def int8_linear(x: Tensor, weight: Tensor, scale: Tensor, situ: bool, groupsize: int = 256) -> Tensor:
    """Keep the packed INT8 kernel and optional SiTU activation opaque to Dynamo."""
    import comfy_kitchen as ck

    return ck.int8_linear(
        x, weight, scale, out_dtype=x.dtype, convrot=True, convrot_groupsize=groupsize,
        input_act="situ" if situ else None,
    )


@int8_linear.register_fake
def _linear_shape(x, weight, scale, situ, groupsize=256):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


# Keep per-call Python dispatch out of Dynamo's guards. All tensor inputs,
# including the per-block norm weights, still cross the graph boundary.
_dispatch = ContextVar("moss_attention_dispatch")


@torch.library.custom_op("moss_accel::attention", mutates_args=())
def attention(q: Tensor, k: Tensor, v: Tensor, qw: Tensor, kw: Tensor, pe: Tensor,
              heads: int, eps: float) -> Tensor:
    from comfy.ldm.moss_image.model import AttentionTensorContainer, optimized_attention
    from comfy.quant_ops import ck

    preferred, options = _dispatch.get()
    shape = (*q.shape[:2], heads, -1)
    q, k = ck.rms_rope_split_half(q.view(shape), k.view(shape), pe, qw, kw, eps)
    q, k, v = map(AttentionTensorContainer, (q.flatten(2), k.flatten(2), v))
    return optimized_attention(q, k, v, heads, mask=None, transformer_options=options,
                               preferred_attention=preferred).contiguous()


@attention.register_fake
def _attention_shape(q, k, v, qw, kw, pe, heads, eps):
    return q.new_empty(q.shape)


def block_body(x, mod, pe, norm1, norm2, qw, kw, heads, eps, qkv, out, up, down):
    from comfy.ldm.moss_image.model import modulate, residual

    def linear(x, params, situ=False):
        codes, scale, groupsize = params
        return int8_linear(x, codes, scale, situ, groupsize)

    y = modulate(x, norm1, mod, 0, None)
    q, k, v = linear(y, qkv).chunk(3, dim=-1)
    y = attention(q, k, v, qw.to(q), kw.to(k), pe, heads, eps)
    x = residual(x, linear(y, out), mod, 2, None)
    y = linear(modulate(x, norm2, mod, 3, None), up)
    return residual(x, linear(y, down, True), mod, 5, None)


def bind_block(block, compiled, weights):
    from .lora_delivery import _guarded_forward

    device = weights[0][0].device

    def forward(x, mod, pe, transformer_options={}, ref=None, ref_kv=None, kv_out=None, mask=None):
        if x.device != device or ref is not None or ref_kv is not None or kv_out is not None or mask is not None:
            return type(block).forward(block, x, mod, pe, transformer_options, ref, ref_kv, kv_out, mask)

        token = _dispatch.set((block.comfy_attention, transformer_options))
        try:
            return compiled(x, mod, pe, block.norm1, block.norm2, block.q_norm.weight, block.k_norm.weight,
                            block.num_heads, block.q_norm.eps, *weights)
        finally:
            _dispatch.reset(token)

    return _guarded_forward(block, forward)


@torch.library.custom_op("moss_accel::sage_nhd", mutates_args=())
def sage_nhd(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Non-causal SageAttention for MOSS [batch, tokens, heads, head_dim] tensors."""
    from sageattention import sageattn

    return sageattn(q, k, v, tensor_layout="NHD", is_causal=False, smooth_k=False).contiguous()


@sage_nhd.register_fake
def _sage_shape(q, k, v):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def compile_block(block):
    """Compile a block using the opaque ops above, preserving intermediate BF16 rounding."""
    return torch.compile(block, fullgraph=True, dynamic=False, options={"emulate_precision_casts": True})

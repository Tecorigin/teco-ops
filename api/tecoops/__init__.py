import torch

from ._torch_ext import (
    causal_conv1d_fn_torch,
    flash_attn_varlen_func,
    flatten_rays,
    morton3D_invert,
    reduce_variance,
    reshape_and_cache,
    rms_norm,
)

__all__ = [
    'causal_conv1d_fn_torch',
    'flash_attn_varlen_func',
    'flatten_rays',
    'morton3D_invert',
    'reduce_variance',
    'reshape_and_cache',
    'rms_norm',
]

# The dispatcher records the mutable output and recurrent state arguments.
rwkv7_forward = torch.ops.tecoops.rwkv7_forward
rwkv7_decode = torch.ops.tecoops.rwkv7_decode
rwkv7_mix = torch.ops.tecoops.rwkv7_mix
rwkv7_prefill_mix = torch.ops.tecoops.rwkv7_prefill_mix
rwkv7_prefill_channel_mix = torch.ops.tecoops.rwkv7_prefill_channel_mix
rwkv7_adjust_kv = torch.ops.tecoops.rwkv7_adjust_kv
rwkv7_prepare_kv = torch.ops.tecoops.rwkv7_prepare_kv
rwkv7_time_mix_output = torch.ops.tecoops.rwkv7_time_mix_output
rwkv7_ffn_pointwise = torch.ops.tecoops.rwkv7_ffn_pointwise
rwkv7_gate_outputs = torch.ops.tecoops.rwkv7_gate_outputs

__all__ += [
    'rwkv7_forward',
    'rwkv7_decode',
    'rwkv7_mix',
    'rwkv7_prefill_mix',
    'rwkv7_prefill_channel_mix',
    'rwkv7_adjust_kv',
    'rwkv7_prepare_kv',
    'rwkv7_time_mix_output',
    'rwkv7_ffn_pointwise',
    'rwkv7_gate_outputs',
]

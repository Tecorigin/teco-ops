import torch

# linear_stream/weight_stream_gemv use their own FP32 reduction order and do not
# promise bitwise equality with F.linear or the vendor GEMM. Validate the model's
# numerical tolerance for each supported shape; see doc/op_docs/weight_stream_gemv.md.
from ._torch_ext import flatten_rays, morton3D_invert, reshape_and_cache, rms_norm, flash_attn_varlen_func, causal_conv1d_fn_torch, weight_stream_gemv, linear_stream

__all__ = ['flatten_rays', 'morton3D_invert', 'reshape_and_cache', 'rms_norm', 'flash_attn_varlen_func', 'causal_conv1d_fn_torch', 'weight_stream_gemv', 'linear_stream']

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
    'rwkv7_forward', 'rwkv7_decode', 'rwkv7_mix', 'rwkv7_prefill_mix',
    'rwkv7_prefill_channel_mix', 'rwkv7_adjust_kv',
    'rwkv7_prepare_kv', 'rwkv7_time_mix_output', 'rwkv7_ffn_pointwise',
    'rwkv7_gate_outputs',
]

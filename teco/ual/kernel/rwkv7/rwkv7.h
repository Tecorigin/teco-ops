// BSD 3- Clause License Copyright (c) 2024, Tecorigin Co., Ltd. All rights
// reserved.
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// Redistributions of source code must retain the above copyright notice,
// this list of conditions and the following disclaimer.
// Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution.
// Neither the name of the copyright holder nor the names of its contributors
// may be used to endorse or promote products derived from this software
// without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION)
// HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
// STRICT LIABILITY,OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)  ARISING IN ANY
// WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY
// OF SUCH DAMAGE.

#ifndef TECO_UAL_KERNEL_RWKV7_RWKV7_H_
#define TECO_UAL_KERNEL_RWKV7_RWKV7_H_
#include "ual/args/rwkv7_args.h"
__global__ void teco_slave_rwkv7_forward_simd_8heads(tecoops::ual::args::Rwkv7ForwardArgs arg);
__global__ void teco_slave_rwkv7_forward_generic(tecoops::ual::args::Rwkv7ForwardArgs arg);
__global__ void teco_slave_rwkv7_decode_8(tecoops::ual::args::Rwkv7DecodeArgs arg);
__global__ void teco_slave_rwkv7_decode_16(tecoops::ual::args::Rwkv7DecodeArgs arg);
__global__ void teco_slave_rwkv7_decode_64(tecoops::ual::args::Rwkv7DecodeArgs arg);
__global__ void teco_slave_rwkv7_mix_128(tecoops::ual::args::Rwkv7MixArgs arg);
__global__ void teco_slave_rwkv7_mix_scalar(tecoops::ual::args::Rwkv7MixArgs arg);
__global__ void teco_slave_rwkv7_prefill_mix_1(tecoops::ual::args::Rwkv7PrefillMixArgs arg);
__global__ void teco_slave_rwkv7_prefill_mix_6(tecoops::ual::args::Rwkv7PrefillMixArgs arg);
__global__ void teco_slave_rwkv7_adjust_kv(tecoops::ual::args::Rwkv7AdjustKvArgs arg);
__global__ void teco_slave_rwkv7_prepare_kv(tecoops::ual::args::Rwkv7PrepareKvArgs arg);
__global__ void teco_slave_rwkv7_time_mix_output_tiled_fp16(
    tecoops::ual::args::Rwkv7TimeMixOutputArgs arg);
__global__ void teco_slave_rwkv7_time_mix_output_fp16(
    tecoops::ual::args::Rwkv7TimeMixOutputArgs arg);
__global__ void teco_slave_rwkv7_ffn_mix(tecoops::ual::args::Rwkv7FfnPointwiseArgs arg);
__global__ void teco_slave_rwkv7_ffn_relu_square(tecoops::ual::args::Rwkv7FfnPointwiseArgs arg);
__global__ void teco_slave_rwkv7_gate_outputs(tecoops::ual::args::Rwkv7GateOutputsArgs arg);
#endif  // TECO_UAL_KERNEL_RWKV7_RWKV7_H_

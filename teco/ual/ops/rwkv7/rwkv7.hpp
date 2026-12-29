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

#ifndef TECO_UAL_OPS_RWKV7_RWKV7_HPP_
#define TECO_UAL_OPS_RWKV7_RWKV7_HPP_
#include "ual/kernel/rwkv7/rwkv7.h"
#include "ual/ops/base_op.hpp"

namespace tecoops {
namespace ual {
namespace ops {
template <typename Args>
struct Rwkv7Type {
    using ArgsType = Args;
    using PatchType = Args;
    using RetType = void;
    using PImplType = void (*)(Args);
};

struct Rwkv7ForwardOp : BaseOp<Rwkv7ForwardOp, Rwkv7Type<args::Rwkv7ForwardArgs>> {
    Status findImpl(const PatchType* p) {
        if (p->heads == 8 && p->steps > 1) {
            setInstance(teco_slave_rwkv7_forward_simd_8heads,
                        "teco_slave_rwkv7_forward_simd_8heads");
            return Status::SUCCESS;
        }
        setInstance(teco_slave_rwkv7_forward_generic, "teco_slave_rwkv7_forward_generic");
        return Status::SUCCESS;
    }
};

struct Rwkv7DecodeOp : BaseOp<Rwkv7DecodeOp, Rwkv7Type<args::Rwkv7DecodeArgs>> {
    Status findImpl(const PatchType* p) {
        if (p->heads < 8) {
            setInstance(teco_slave_rwkv7_decode_8, "teco_slave_rwkv7_decode_8");
            return Status::SUCCESS;
        }
        if (p->heads <= 16) {
            setInstance(teco_slave_rwkv7_decode_16, "teco_slave_rwkv7_decode_16");
            return Status::SUCCESS;
        }
        setInstance(teco_slave_rwkv7_decode_64, "teco_slave_rwkv7_decode_64");
        return Status::SUCCESS;
    }
};

struct Rwkv7MixOp : BaseOp<Rwkv7MixOp, Rwkv7Type<args::Rwkv7MixArgs>> {
    Status findImpl(const PatchType* p) {
        if (p->channels % 128 == 0) {
            setInstance(teco_slave_rwkv7_mix_128, "teco_slave_rwkv7_mix_128");
            return Status::SUCCESS;
        }
        setInstance(teco_slave_rwkv7_mix_scalar, "teco_slave_rwkv7_mix_scalar");
        return Status::SUCCESS;
    }
};

struct Rwkv7PrefillMixOp : BaseOp<Rwkv7PrefillMixOp, Rwkv7Type<args::Rwkv7PrefillMixArgs>> {
    Status findImpl(const PatchType* p) {
        if (p->branches == 1) {
            setInstance(teco_slave_rwkv7_prefill_mix_1, "teco_slave_rwkv7_prefill_mix_1");
            return Status::SUCCESS;
        }
        setInstance(teco_slave_rwkv7_prefill_mix_6, "teco_slave_rwkv7_prefill_mix_6");
        return Status::SUCCESS;
    }
};

struct Rwkv7AdjustKvOp : BaseOp<Rwkv7AdjustKvOp, Rwkv7Type<args::Rwkv7AdjustKvArgs>> {
    Status findImpl(const PatchType*) {
        setInstance(teco_slave_rwkv7_adjust_kv, "teco_slave_rwkv7_adjust_kv");
        return Status::SUCCESS;
    }
};

struct Rwkv7PrepareKvOp : BaseOp<Rwkv7PrepareKvOp, Rwkv7Type<args::Rwkv7PrepareKvArgs>> {
    Status findImpl(const PatchType*) {
        setInstance(teco_slave_rwkv7_prepare_kv, "teco_slave_rwkv7_prepare_kv");
        return Status::SUCCESS;
    }
};

struct Rwkv7TimeMixOutputOp
    : BaseOp<Rwkv7TimeMixOutputOp, Rwkv7Type<args::Rwkv7TimeMixOutputArgs>> {
    Status findImpl(const PatchType* p) {
        if (p->heads >= 256 && p->heads % 8 == 0) {
            setInstance(teco_slave_rwkv7_time_mix_output_tiled_fp16,
                        "teco_slave_rwkv7_time_mix_output_tiled_fp16");
            return Status::SUCCESS;
        }
        setInstance(teco_slave_rwkv7_time_mix_output_fp16, "teco_slave_rwkv7_time_mix_output_fp16");
        return Status::SUCCESS;
    }
};

struct Rwkv7FfnPointwiseOp : BaseOp<Rwkv7FfnPointwiseOp, Rwkv7Type<args::Rwkv7FfnPointwiseArgs>> {
    Status findImpl(const PatchType* p) {
        if (p->mix == 1) {
            setInstance(teco_slave_rwkv7_ffn_mix, "teco_slave_rwkv7_ffn_mix");
            return Status::SUCCESS;
        }
        setInstance(teco_slave_rwkv7_ffn_relu_square, "teco_slave_rwkv7_ffn_relu_square");
        return Status::SUCCESS;
    }
};

struct Rwkv7GateOutputsOp : BaseOp<Rwkv7GateOutputsOp, Rwkv7Type<args::Rwkv7GateOutputsArgs>> {
    Status findImpl(const PatchType*) {
        setInstance(teco_slave_rwkv7_gate_outputs, "teco_slave_rwkv7_gate_outputs");
        return Status::SUCCESS;
    }
};
}  // namespace ops
}  // namespace ual
}  // namespace tecoops
#endif  // TECO_UAL_OPS_RWKV7_RWKV7_HPP_

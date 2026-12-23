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

#include "ual/ops/rwkv7/rwkv7.hpp"

#include <climits>

#include "interface/common/convert.h"
#include "interface/common/macro.h"
#include "interface/include/builtin_type.h"
#include "interface/include/tecoops.h"

tecoopsStatus_t tecoopsRwkv7Forward(tecoopsHandle_t handle, const void* input, const void* initial,
                                    void* output, void* final, int steps, int heads) {
    if (!handle) {
        return TECOOPS_STATUS_NOT_INITIALIZED;
    }
    if (!(input && initial && output && final &&
          (steps > 0 && heads > 0 && heads <= INT_MAX / 4096 && steps <= INT_MAX / 384 / heads))) {
        return TECOOPS_STATUS_BAD_PARAM;
    }
    tecoops::ual::args::Rwkv7ForwardArgs arg {input, initial, output, final, steps, heads};
    RUN_OP(tecoops::ual::ops::Rwkv7ForwardOp, arg, arg, handle);
    return sdaaGetLastError() == sdaaSuccess ? TECOOPS_STATUS_SUCCESS
                                             : TECOOPS_STATUS_INTERNAL_ERROR;
}

tecoopsStatus_t tecoopsRwkv7Decode(tecoopsHandle_t handle, const void* r, const void* decay,
                                   const void* k, const void* v, const void* kk, const void* a,
                                   void* cache, void* output, int heads) {
    if (!handle) {
        return TECOOPS_STATUS_NOT_INITIALIZED;
    }
    if (!(r && decay && k && v && kk && a && cache && output &&
          (heads > 0 && heads <= INT_MAX / 4096))) {
        return TECOOPS_STATUS_BAD_PARAM;
    }
    tecoops::ual::args::Rwkv7DecodeArgs arg {r, decay, k, v, kk, a, cache, output, heads};
    RUN_OP(tecoops::ual::ops::Rwkv7DecodeOp, arg, arg, handle);
    return sdaaGetLastError() == sdaaSuccess ? TECOOPS_STATUS_SUCCESS
                                             : TECOOPS_STATUS_INTERNAL_ERROR;
}

tecoopsStatus_t tecoopsRwkv7DecodeMix(tecoopsHandle_t handle, const void* current,
                                      const void* previous, const void* weights, void* dest,
                                      int channels, void* next_shift) {
    if (!handle) {
        return TECOOPS_STATUS_NOT_INITIALIZED;
    }
    if (!(current && previous && weights && dest &&
          (channels > 0 && channels <= INT_MAX / 6 && channels % 64 == 0))) {
        return TECOOPS_STATUS_BAD_PARAM;
    }
    tecoops::ual::args::Rwkv7MixArgs arg {current, previous, weights, dest, channels, next_shift};
    RUN_OP(tecoops::ual::ops::Rwkv7MixOp, arg, arg, handle);
    return sdaaGetLastError() == sdaaSuccess ? TECOOPS_STATUS_SUCCESS
                                             : TECOOPS_STATUS_INTERNAL_ERROR;
}

static tecoopsStatus_t rwkv7_prefill_mix(tecoopsHandle_t handle, const void* current,
                                         const void* previous, const void* weights, void* dest,
                                         int steps, int channels, int branches) {
    if (!handle) {
        return TECOOPS_STATUS_NOT_INITIALIZED;
    }
    if (!current || !previous || !weights || !dest || channels <= 0 || channels > 4096 ||
        channels % 64 != 0 || steps <= 0 || steps > INT_MAX / branches / channels) {
        return TECOOPS_STATUS_BAD_PARAM;
    }
    tecoops::ual::args::Rwkv7PrefillMixArgs arg {current, previous, weights, dest,
                                                 steps,   channels, branches};
    RUN_OP(tecoops::ual::ops::Rwkv7PrefillMixOp, arg, arg, handle);
    return sdaaGetLastError() == sdaaSuccess ? TECOOPS_STATUS_SUCCESS
                                             : TECOOPS_STATUS_INTERNAL_ERROR;
}

tecoopsStatus_t tecoopsRwkv7PrefillMix(tecoopsHandle_t handle, const void* current,
                                       const void* previous, const void* weights, void* dest,
                                       int steps, int channels) {
    return rwkv7_prefill_mix(handle, current, previous, weights, dest, steps, channels, 6);
}

tecoopsStatus_t tecoopsRwkv7PrefillChannelMix(tecoopsHandle_t handle, const void* current,
                                              const void* previous, const void* weights, void* dest,
                                              int steps, int channels) {
    return rwkv7_prefill_mix(handle, current, previous, weights, dest, steps, channels, 1);
}

tecoopsStatus_t tecoopsRwkv7AdjustKv(tecoopsHandle_t handle, const void* k, const void* v,
                                     const void* a, const void* ka, const void* first,
                                     const void* gate, void* out_k, void* out_v, int channels) {
    if (!handle) {
        return TECOOPS_STATUS_NOT_INITIALIZED;
    }
    if (!(k && v && a && ka && first && gate && out_k && out_v &&
          (channels > 0 && channels % 16 == 0))) {
        return TECOOPS_STATUS_BAD_PARAM;
    }
    tecoops::ual::args::Rwkv7AdjustKvArgs arg {k, v, a, ka, first, gate, out_k, out_v, channels};
    RUN_OP(tecoops::ual::ops::Rwkv7AdjustKvOp, arg, arg, handle);
    return sdaaGetLastError() == sdaaSuccess ? TECOOPS_STATUS_SUCCESS
                                             : TECOOPS_STATUS_INTERNAL_ERROR;
}

tecoopsStatus_t tecoopsRwkv7PrepareKv(tecoopsHandle_t handle, const void* k, const void* v,
                                      const void* a, const void* ka, const void* first,
                                      const void* gate, const void* kk_weight, void* out_k,
                                      void* out_v, void* out_kk, int heads) {
    if (!handle) {
        return TECOOPS_STATUS_NOT_INITIALIZED;
    }
    if (!(k && v && a && ka && first && gate && kk_weight && out_k && out_v && out_kk &&
          (heads > 0 && heads <= INT_MAX / 64))) {
        return TECOOPS_STATUS_BAD_PARAM;
    }
    tecoops::ual::args::Rwkv7PrepareKvArgs arg {k,         v,     a,     ka,     first, gate,
                                                kk_weight, out_k, out_v, out_kk, heads};
    RUN_OP(tecoops::ual::ops::Rwkv7PrepareKvOp, arg, arg, handle);
    return sdaaGetLastError() == sdaaSuccess ? TECOOPS_STATUS_SUCCESS
                                             : TECOOPS_STATUS_INTERNAL_ERROR;
}

tecoopsStatus_t tecoopsRwkv7TimeMixOutput(tecoopsHandle_t handle, const void* wkv, const void* r,
                                          const void* k, const void* v, const void* rk,
                                          const void* gain, const void* weight, const void* bias,
                                          void* output, float eps, int heads) {
    if (!handle) {
        return TECOOPS_STATUS_NOT_INITIALIZED;
    }
    if (!(wkv && r && k && v && rk && gain && weight && bias && output &&
          (heads > 0 && heads <= INT_MAX / 64))) {
        return TECOOPS_STATUS_BAD_PARAM;
    }
    tecoops::ual::args::Rwkv7TimeMixOutputArgs arg {wkv,    r,    k,      v,   rk,   gain,
                                                    weight, bias, output, eps, heads};
    RUN_OP(tecoops::ual::ops::Rwkv7TimeMixOutputOp, arg, arg, handle);
    return sdaaGetLastError() == sdaaSuccess ? TECOOPS_STATUS_SUCCESS
                                             : TECOOPS_STATUS_INTERNAL_ERROR;
}

tecoopsStatus_t tecoopsRwkv7FfnPointwise(tecoopsHandle_t handle, const void* input, const void* old,
                                         const void* coeff, void* output, int channels, int mix,
                                         void* next_shift) {
    if (!handle) {
        return TECOOPS_STATUS_NOT_INITIALIZED;
    }
    if (!(input && output &&
          (channels > 0 && channels % 64 == 0 && (mix == 0 || mix == 1) &&
           (mix ? old && coeff : !old && !coeff && !next_shift)))) {
        return TECOOPS_STATUS_BAD_PARAM;
    }
    tecoops::ual::args::Rwkv7FfnPointwiseArgs arg {input,    old, coeff,     output,
                                                   channels, mix, next_shift};
    RUN_OP(tecoops::ual::ops::Rwkv7FfnPointwiseOp, arg, arg, handle);
    return sdaaGetLastError() == sdaaSuccess ? TECOOPS_STATUS_SUCCESS
                                             : TECOOPS_STATUS_INTERNAL_ERROR;
}

tecoopsStatus_t tecoopsRwkv7GateOutputs(tecoopsHandle_t handle, const void* w, const void* a,
                                        const void* v, const void* w0, const void* a0,
                                        const void* v0, void* decay, void* alpha, void* gate,
                                        int channels) {
    if (!handle) {
        return TECOOPS_STATUS_NOT_INITIALIZED;
    }
    if (!(w && a && v && w0 && a0 && v0 && decay && alpha && gate &&
          (channels > 0 && channels % 16 == 0))) {
        return TECOOPS_STATUS_BAD_PARAM;
    }
    tecoops::ual::args::Rwkv7GateOutputsArgs arg {w,  a,     v,     w0,   a0,
                                                  v0, decay, alpha, gate, channels};
    RUN_OP(tecoops::ual::ops::Rwkv7GateOutputsOp, arg, arg, handle);
    return sdaaGetLastError() == sdaaSuccess ? TECOOPS_STATUS_SUCCESS
                                             : TECOOPS_STATUS_INTERNAL_ERROR;
}

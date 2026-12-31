// BSD 3-Clause License
//
// Copyright (c) 2024, Tecorigin Co., Ltd.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include <torch/extension.h>
#include <torch_sdaa/sdaa_extension.h>

#include "interface/include/tecoops.h"

static tecoopsHandle_t g_handle = nullptr;

static tecoopsHandle_t getGlobalHandle() {
    if (g_handle == nullptr) {
        tecoopsCreate(&g_handle);
    }
    return g_handle;
}

void flatten_rays_torch(torch::Tensor rays, uint32_t N, uint32_t M, torch::Tensor res) {
    tecoopsHandle_t handle = getGlobalHandle();
    tecoopsFlattenRays(handle,
                       rays.data_ptr<int>(),
                       N, M,
                       res.data_ptr<int>(),
                       TECOOPS_ALGO_0);
}

void morton3D_invert_torch(torch::Tensor indices, uint32_t N, torch::Tensor coords) {
    tecoopsHandle_t handle = getGlobalHandle();
    tecoopsMorton3DInvert(handle,
                          indices.data_ptr<int>(),
                          N,
                          coords.data_ptr<int>());
}

void reshape_and_cache_torch(
    torch::Tensor key, torch::Tensor value,
    torch::Tensor slot_mapping,
    torch::Tensor key_cache, torch::Tensor value_cache) {
    tecoopsHandle_t handle = getGlobalHandle();
    int num_tokens = key.size(0);
    int num_kv_heads = key.size(1);
    int head_size = key.size(2);
    int num_blocks = key_cache.size(0);
    int block_size = key_cache.size(2);

    tecoopsReshapeAndCache(
        handle,
        key.data_ptr(), value.data_ptr(),
        slot_mapping.data_ptr<int64_t>(),
        key_cache.data_ptr(), value_cache.data_ptr(),
        num_tokens, num_kv_heads, head_size,
        num_blocks, block_size);
}

void rms_norm_torch(
    torch::Tensor input, torch::Tensor weight,
    c10::optional<torch::Tensor> residual,
    torch::Tensor output, c10::optional<torch::Tensor> residual_out,
    double eps) {
    tecoopsHandle_t handle = getGlobalHandle();
    int num_tokens = input.size(0);
    int hidden_size = input.size(1);

    const void *residual_ptr = residual.has_value() ? residual.value().data_ptr() : nullptr;
    void *res_out_ptr = residual_out.has_value() ? residual_out.value().data_ptr() : nullptr;

    tecoopsRmsNorm(handle,
                   input.data_ptr(), weight.data_ptr(),
                   residual_ptr, output.data_ptr(), res_out_ptr,
                   num_tokens, hidden_size, static_cast<float>(eps));
}

void weight_stream_gemv_torch(
    torch::Tensor x, torch::Tensor weight, torch::Tensor out) {
    TORCH_CHECK(x.is_privateuseone() && weight.device() == x.device() &&
                out.device() == x.device(),
                "weight_stream_gemv requires all tensors on the same SDAA device");
    TORCH_CHECK(x.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf &&
                out.scalar_type() == at::kHalf && x.is_contiguous() &&
                weight.is_contiguous() && out.is_contiguous(),
                "weight_stream_gemv requires contiguous fp16 tensors");
    TORCH_CHECK(weight.dim() == 2 && x.numel() == weight.size(1) &&
                out.numel() == weight.size(0),
                "weight_stream_gemv expects k inputs, [n, k] weights and n outputs");
    tecoopsHandle_t handle = getGlobalHandle();
    // Keep the launch on the caller's current SDAA stream, like rms_norm.
    tecoopsSetStream(handle, torch::sdaa::getCurrentSDAAStream());
    int n = static_cast<int>(weight.size(0));
    int k = static_cast<int>(weight.size(1));

    tecoopsStatus_t status = tecoopsWeightStreamGemv(handle,
                            x.data_ptr(), weight.data_ptr(), out.data_ptr(),
                            n, k);
    // Fail-closed: do not swallow the C ABI status. The interface rejects every
    // shape outside the alignment contract before launching a kernel, so a
    // discarded status would hand the caller an untouched (uninitialised) output
    // tensor that "looks fine". See doc/op_docs/weight_stream_gemv.md.
    TORCH_CHECK(status == TECOOPS_STATUS_SUCCESS,
                "weight_stream_gemv rejected the call (status=",
                static_cast<int>(status), ": ", tecoopsGetErrorString(status),
                "); requires a contiguous fp16 [k] x [n, k] pair with "
                "n % 64 == 0 and k % 16 == 0; the output tensor was not written.");
}

// Drop-in replacement for torch.nn.functional.linear that uses the M=1
// weight-streaming GEMV when the call really is a single decode row, and the
// vendor GEMM otherwise (prefill / profiling / any unsupported shape).
//
// The selection is deliberately in C++ inside ONE opaque custom operator: a
// Python-level shape test would be traced by Dynamo, and the traced decode graph
// would then keep whichever branch the profiling trace (M = max_num_batched_tokens)
// happened to see.  Keeping it here means the operator is a single graph node that
// always executes, and the runtime shape decides.
torch::Tensor linear_stream_torch(torch::Tensor x, torch::Tensor weight,
                                  c10::optional<torch::Tensor> bias) {
    const int64_t n = weight.size(0);
    const int64_t k = weight.size(1);
    const bool single_row = (x.dim() == 2 && x.size(0) == 1 && x.size(1) == k);

    if (single_row && weight.dim() == 2 && n > 0 && k > 0 &&
        x.is_privateuseone() && weight.device() == x.device() &&
        x.scalar_type() == at::kHalf &&
        weight.scalar_type() == at::kHalf && x.is_contiguous() &&
        weight.is_contiguous() && (n % 64 == 0) && (k % 16 == 0)) {
        auto out = torch::empty({n}, x.options());
        // Share the checked launch so a failed GEMV cannot expose an unwritten row.
        weight_stream_gemv_torch(x, weight, out);
        auto res = out.unsqueeze(0);
        if (bias.has_value() && bias->defined()) {
            res = res + bias->to(res.scalar_type());
        }
        return res;
    }

    at::Tensor b = (bias.has_value() && bias->defined()) ? bias.value() : at::Tensor();
    return torch::linear(x, weight, b);
}

void flash_attn_varlen_func_torch(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    int max_seqlen_q,
    torch::Tensor cu_seqlens_q,
    int max_seqlen_k,
    torch::Tensor cu_seqlens_k,
    torch::Tensor seqused_k,
    double softmax_scale,
    bool causal,
    torch::Tensor window_size,
    torch::Tensor block_table,
    bool return_softmax_lse,
    torch::Tensor out) {

    int batch_size = seqused_k.size(0);
    int max_block_num = k.size(0);

    // parse q_seq_lens
    auto cu_seqlens_q_cpu = cu_seqlens_q.cpu();
    auto cu_ptr = cu_seqlens_q_cpu.data_ptr<int>();
    auto q_lens_cpu = torch::empty({batch_size}, torch::kInt32);
    auto ql_cpu_ptr = q_lens_cpu.data_ptr<int>();
    for (int b = 0; b < batch_size; b++) {
        ql_cpu_ptr[b] = cu_ptr[b + 1] - cu_ptr[b];
    }
    auto q_lens = q_lens_cpu.to("sdaa");

    if (!out.defined()) {
        out = torch::zeros_like(q);
    } else {
        out.zero_();
    }

    tecoopsHandle_t handle = getGlobalHandle();
    tecoopsTensorDescriptor_t blockTableDesc, qDataDesc, kCacheDesc, vCacheDesc, oDataDesc;
    auto make_desc = [&](tecoopsTensorDescriptor_t &desc, tecoopsDataType_t dtype,
                         torch::Tensor &t) {
        tecoopsCreateTensorDescriptor(&desc);
        int ndim = t.dim();
        std::vector<int> dims(ndim);
        for (int i = 0; i < ndim; i++) dims[i] = t.size(i);
        tecoopsSetTensorNdDescriptor(desc, dtype, ndim, dims.data(), nullptr);
    };
    make_desc(blockTableDesc, TECOOPS_DATA_INT32, block_table);
    make_desc(qDataDesc, TECOOPS_DATA_HALF, q);
    make_desc(kCacheDesc, TECOOPS_DATA_HALF, k);
    make_desc(vCacheDesc, TECOOPS_DATA_HALF, v);
    make_desc(oDataDesc, TECOOPS_DATA_HALF, out);

    tecoopsFlashAttention(handle,
                          max_seqlen_q, max_seqlen_k, max_block_num,
                          (const int*)q_lens.data_ptr(), (const int *)seqused_k.data_ptr(),
                          blockTableDesc, block_table.data_ptr(),
                          qDataDesc, q.data_ptr(),
                          kCacheDesc, k.data_ptr(),
                          vCacheDesc, v.data_ptr(),
                          oDataDesc, out.data_ptr(),
                          /*workspace=*/nullptr);

    tecoopsDestroyTensorDescriptor(blockTableDesc);
    tecoopsDestroyTensorDescriptor(qDataDesc);
    tecoopsDestroyTensorDescriptor(kCacheDesc);
    tecoopsDestroyTensorDescriptor(vCacheDesc);
    tecoopsDestroyTensorDescriptor(oDataDesc);
}

void causal_conv1d_fn_torch(
    torch::Tensor out,          // [dim, totalSeqLen]  (modified in-place)
    torch::Tensor conv_states,  // [num_entries, convStateLen, dim]  (modified in-place)
    torch::Tensor x,            // [dim, totalSeqLen]
    torch::Tensor weight,       // [width, dim]
    torch::Tensor query_start_loc,  // [batch+1] int32
    torch::Tensor cache_indices,    // [batch] int32
    torch::Tensor has_initial_state, // [batch] int8
    int64_t pad_slot_id) {
    tecoopsHandle_t handle = getGlobalHandle();

    int dim = x.size(0);
    int totalSeqLen = x.size(1);
    int batch = query_start_loc.size(0) - 1;
    int width = weight.size(0);
    int convStateStride = conv_states.stride(0);
    int xSeqStride = dim;
    int outSeqStride = dim;

    // C API expects [totalSeqLen, dim]; torch passes [dim, totalSeqLen]
    auto x_t = x.t().contiguous();
    auto out_t = out.t().contiguous();

    tecoopsCausalConv1d(
        handle,
        batch, totalSeqLen, dim, width,
        convStateStride, xSeqStride, outSeqStride,
        pad_slot_id,
        /*api_mode=*/0, /*actMode=*/0,
        x_t.data_ptr(),
        conv_states.data_ptr(),
        weight.data_ptr(),
        out_t.data_ptr(),
        query_start_loc.data_ptr<int>(),
        cache_indices.data_ptr<int>(),
        has_initial_state.data_ptr<int8_t>());

    // Copy result from [totalSeqLen, dim] back to original out [dim, totalSeqLen]
    out.copy_(out_t.t());
}

PYBIND11_MODULE(_torch_ext, m) {
    m.def("flatten_rays", &flatten_rays_torch, "flatten_rays (SDAA)");
    m.def("morton3D_invert", &morton3D_invert_torch, "morton3D_invert (SDAA)");
    m.def("reshape_and_cache", &reshape_and_cache_torch, "reshape_and_cache (SDAA)");
    m.def("rms_norm", &rms_norm_torch, "rms_norm (SDAA)");
    m.def("weight_stream_gemv", &weight_stream_gemv_torch, "weight_stream_gemv (SDAA)");
    m.def("linear_stream", &linear_stream_torch, "M=1 weight-streaming linear (SDAA)");
    m.def("flash_attn_varlen_func", &flash_attn_varlen_func_torch, "flash_attn_varlen_func (SDAA)");
    m.def("causal_conv1d_fn_torch", &causal_conv1d_fn_torch, "causal_conv1d_fn_torch (SDAA)");
}

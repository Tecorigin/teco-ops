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

#ifndef TECOOPS_INTERFACE_INCLUDE_TECOOPS_H_
#define TECOOPS_INTERFACE_INCLUDE_TECOOPS_H_

#include <sdaa_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TECOOPS_DIM_MAX 8

typedef enum {
    TECOOPS_STATUS_SUCCESS = 0,
    TECOOPS_STATUS_NOT_INITIALIZED = 1,
    TECOOPS_STATUS_ALLOC_FAILED = 2,
    TECOOPS_STATUS_BAD_PARAM = 3,
    TECOOPS_STATUS_INTERNAL_ERROR = 4,
    TECOOPS_STATUS_INVALID_VALUE = 5,
    TECOOPS_STATUS_NOT_SUPPORTED = 6,
} tecoopsStatus_t;

typedef enum {
    TECOOPS_TENSOR_NCHW = 0, /* row major (wStride = 1, hStride = w) */
    TECOOPS_TENSOR_NHWC = 1, /* feature maps interleaved (cStride = 1) */
    TECOOPS_TENSOR_CHWN =
        2, /* each image point is vector of element of C, vector length in data type */
    TECOOPS_TENSOR_NWHC = 3,
    TECOOPS_TENSOR_NCDHW = 4,
    TECOOPS_TENSOR_NDHWC = 5,
    TECOOPS_TENSOR_CDHWN = 6,
} tecoopsTensorFormat_t;

typedef enum {
    TECOOPS_ALGO_0 = 0,
    TECOOPS_ALGO_1,
    TECOOPS_ALGO_2,
    TECOOPS_ALGO_3,
    TECOOPS_ALGO_4,
    TECOOPS_ALGO_5,
    TECOOPS_ALGO_6,
    TECOOPS_ALGO_7,
    TECOOPS_ALGO_8,
    TECOOPS_ALGO_9,
} tecoopsAlgo_t;

typedef enum {
    TECOOPS_DATA_FLOAT = 0,
    TECOOPS_DATA_HALF = 1,
    TECOOPS_DATA_INT8 = 2,
    TECOOPS_DATA_INT16 = 3,
    TECOOPS_DATA_INT32 = 4,
    TECOOPS_DATA_INT64 = 5,
    TECOOPS_DATA_UINT8 = 6,
    TECOOPS_DATA_BOOL = 7,
    TECOOPS_DATA_DOUBLE = 8,
    TECOOPS_DATA_BFLOAT16 = 9,
    TECOOPS_DATA_COMPLEX_FLOAT = 10,
} tecoopsDataType_t;

typedef struct tecoopsContext *tecoopsHandle_t;
typedef struct tecoopsTensorStruct *tecoopsTensorDescriptor_t;

tecoopsStatus_t tecoopsCreate(tecoopsHandle_t *handle);
tecoopsStatus_t tecoopsDestroy(tecoopsHandle_t handle);
tecoopsStatus_t tecoopsSetStream(tecoopsHandle_t handle, sdaaStream_t stream);
tecoopsStatus_t tecoopsGetStream(tecoopsHandle_t handle, sdaaStream_t *stream);
const char *tecoopsGetErrorString(tecoopsStatus_t status);

// RWKV7 uses head width 64. Forward tensors and recurrent matrices are FP32.
// Decode activations and coefficients are FP16, and recurrent matrices are FP32.
// All buffers are contiguous device allocations. Decode updates cache in place.
// For the mix operators, next_shift may alias the previous token buffer.
tecoopsStatus_t tecoopsRwkv7Forward(
    tecoopsHandle_t handle, const void* input, const void* initial, void* output, void* final,
    int steps, int heads);

tecoopsStatus_t tecoopsRwkv7Decode(
    tecoopsHandle_t handle, const void* r, const void* decay, const void* k, const void* v,
    const void* kk, const void* a, void* cache, void* output, int heads);

// Single-step mix, exposed as rwkv7_mix in Python and MIX in the Zoo protocol.
tecoopsStatus_t tecoopsRwkv7DecodeMix(
    tecoopsHandle_t handle, const void* current, const void* previous, const void* weights,
    void* dest, int channels, void* next_shift);

// Mix the first token with previous, and each later token with its predecessor.
// Weights are [6, C], current is [T, C], previous is [C], and dest is [6, T, C].
tecoopsStatus_t tecoopsRwkv7PrefillMix(
    tecoopsHandle_t handle, const void* current, const void* previous, const void* weights,
    void* dest, int steps, int channels);

// Single Channel Mix branch. Weights and previous are [C], current and dest are [T, C].
tecoopsStatus_t tecoopsRwkv7PrefillChannelMix(
    tecoopsHandle_t handle, const void* current, const void* previous, const void* weights,
    void* dest, int steps, int channels);

tecoopsStatus_t tecoopsRwkv7AdjustKv(
    tecoopsHandle_t handle, const void* k, const void* v, const void* a, const void* ka,
    const void* first, const void* gate, void* out_k, void* out_v, int channels);

// Each head of k * kk_weight must have a nonzero FP16 L2 norm.
tecoopsStatus_t tecoopsRwkv7PrepareKv(
    tecoopsHandle_t handle, const void* k, const void* v, const void* a, const void* ka,
    const void* first, const void* gate, const void* kk_weight, void* out_k, void* out_v,
    void* out_kk, int heads);

tecoopsStatus_t tecoopsRwkv7TimeMixOutput(
    tecoopsHandle_t handle, const void* wkv, const void* r, const void* k, const void* v,
    const void* rk, const void* gain, const void* weight, const void* bias, void* output, float eps,
    int heads);

tecoopsStatus_t tecoopsRwkv7FfnPointwise(
    tecoopsHandle_t handle, const void* input, const void* old, const void* coeff, void* output,
    int channels, int mix, void* next_shift);

tecoopsStatus_t tecoopsRwkv7GateOutputs(
    tecoopsHandle_t handle, const void* w, const void* a, const void* v, const void* w0,
    const void* a0, const void* v0, void* decay, void* alpha, void* gate, int channels);

tecoopsStatus_t tecoopsCreateTensorDescriptor(tecoopsTensorDescriptor_t *tensorDesc);

tecoopsStatus_t tecoopsSetTensor4dDescriptor(tecoopsTensorDescriptor_t tensorDesc,
                                             tecoopsTensorFormat_t format,
                                             tecoopsDataType_t dataType,  // image data type
                                             int n,   // number of inputs (batch size)
                                             int c,   // number of input feature maps
                                             int h,   // height of input section
                                             int w);  // width of input section

tecoopsStatus_t tecoopsGetTensor4dDescriptor(const tecoopsTensorDescriptor_t tensorDesc,
                                             tecoopsDataType_t* dataType,  // image data type
                                             int* n,  // number of inputs (batch size)
                                             int* c,  // number of input feature maps
                                             int* h,  // height of input section
                                             int* w,  // width of input section
                                             int* nStride, int* cStride, int* hStride,
                                             int* wStride);

tecoopsStatus_t tecoopsSetTensorNdDescriptor(tecoopsTensorDescriptor_t tensorDesc,
                                             tecoopsDataType_t dataType, int nbDims,
                                             const int dimA[], const int strideA[]);

tecoopsStatus_t tecoopsGetTensorNdDescriptor(const tecoopsTensorDescriptor_t tensorDesc,
                                             int nbDimsRequested, tecoopsDataType_t* dataType,
                                             int* nbDims, int dimA[], int strideA[]);

tecoopsStatus_t tecoopsDestroyTensorDescriptor(tecoopsTensorDescriptor_t tensorDesc);

tecoopsStatus_t tecoopsFlattenRays(tecoopsHandle_t handle, const int* rays, uint32_t N, uint32_t M,
                                   int* res, tecoopsAlgo_t algo);

tecoopsStatus_t tecoopsMemset(tecoopsHandle_t handle, void* x, const int value, size_t size);

tecoopsStatus_t tecoopsReshapeAndCache(
    tecoopsHandle_t handle,
    const void *key, const void *value,
    const int64_t *slot_mapping,
    void *key_cache, void *value_cache,
    int num_tokens, int num_kv_heads, int head_size,
    int num_blocks, int block_size);

tecoopsStatus_t tecoopsReduceVariance(const tecoopsHandle_t handle, int axis, int correction,
                                      const tecoopsTensorDescriptor_t xDesc, const void* x,
                                      const tecoopsTensorDescriptor_t yDesc, void* y);

tecoopsStatus_t tecoopsMorton3DInvert(tecoopsHandle_t handle, const int* indices, uint32_t N,
                                      int *coords);

tecoopsStatus_t tecoopsRmsNorm(
    tecoopsHandle_t handle,
    const void *input,
    const void *weight,
    const void *residual,
    void *output,
    void *residual_out,
    int num_tokens,
    int hidden_size,
    float eps);

// Legacy C ABI. q_seq_lens contains one query length per batch item.
tecoopsStatus_t tecoopsFlashAttention(tecoopsHandle_t handle,
                                      int max_seqlen_q, int max_seqlen_k,
                                      int max_block_num, const int *q_seq_lens,
                                      const int *kv_seq_lens,
                                      const tecoopsTensorDescriptor_t blockTableDesc,
                                      const void *blockTable,
                                      const tecoopsTensorDescriptor_t qDataDesc,
                                      const void *qData,
                                      const tecoopsTensorDescriptor_t kCacheDesc,
                                      const void *kCache,
                                      const tecoopsTensorDescriptor_t vCacheDesc,
                                      const void *vCache,
                                      const tecoopsTensorDescriptor_t oDataDesc,
                                      void *oData, void *workspace);

// Canonical cumulative-length entry used by inference plugins and the Python
// binding. cu_seqlens_q=[0, ..., total_tokens] remains device-resident, and
// the UAL kernel derives per-batch lengths without a host round-trip.
tecoopsStatus_t tecoopsFlashAttentionCuSeqlensQ(
    tecoopsHandle_t handle,
    int max_seqlen_q, int max_seqlen_k,
    int max_block_num, const int *cu_seqlens_q,
    const int *kv_seq_lens,
    const tecoopsTensorDescriptor_t blockTableDesc,
    const void *blockTable,
    const tecoopsTensorDescriptor_t qDataDesc,
    const void *qData,
    const tecoopsTensorDescriptor_t kCacheDesc,
    const void *kCache,
    const tecoopsTensorDescriptor_t vCacheDesc,
    const void *vCache,
    const tecoopsTensorDescriptor_t oDataDesc,
    void *oData, void *workspace);

// Explicit finite scale; the original entry keeps 1/sqrt(head_size).
tecoopsStatus_t tecoopsFlashAttentionWithScale(tecoopsHandle_t handle,
                                      int max_seqlen_q, int max_seqlen_k,
                                      int max_block_num, float softmax_scale, const int *q_seq_lens,
                                      const int *kv_seq_lens,
                                      const tecoopsTensorDescriptor_t blockTableDesc,
                                      const void *blockTable,
                                      const tecoopsTensorDescriptor_t qDataDesc,
                                      const void *qData,
                                      const tecoopsTensorDescriptor_t kCacheDesc,
                                      const void *kCache,
                                      const tecoopsTensorDescriptor_t vCacheDesc,
                                      const void *vCache,
                                      const tecoopsTensorDescriptor_t oDataDesc,
                                      void *oData, void *workspace);

// Explicit finite scale with the same device offsets as the cumulative entry.
tecoopsStatus_t tecoopsFlashAttentionCuSeqlensQWithScale(
    tecoopsHandle_t handle,
    int max_seqlen_q, int max_seqlen_k,
    int max_block_num, float softmax_scale, const int *cu_seqlens_q,
    const int *kv_seq_lens,
    const tecoopsTensorDescriptor_t blockTableDesc,
    const void *blockTable,
    const tecoopsTensorDescriptor_t qDataDesc,
    const void *qData,
    const tecoopsTensorDescriptor_t kCacheDesc,
    const void *kCache,
    const tecoopsTensorDescriptor_t vCacheDesc,
    const void *vCache,
    const tecoopsTensorDescriptor_t oDataDesc,
    void *oData, void *workspace);

tecoopsStatus_t tecoopsCausalConv1d(tecoopsHandle_t handle,
                                    int batch,
                                    int totalSeqLen,
                                    int dim,
                                    int width,
                                    int convStateStride,
                                    int xSeqStride,
                                    int outSeqStride,
                                    int padSlotId,
                                    int api_mode,
                                    int actMode,
                                    const void *x,
                                    void *convState,
                                    const void *weight,
                                    void *out,
                                    const int *queryStartLoc,
                                    const int *convStateIndices,
                                    const int8_t *hasInitialState);

#ifdef __cplusplus
}
#endif

#endif  // TECOOPS_INTERFACE_INCLUDE_TECOOPS_H_

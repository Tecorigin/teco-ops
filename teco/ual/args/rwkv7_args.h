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

#ifndef TECO_UAL_ARGS_RWKV7_ARGS_H_
#define TECO_UAL_ARGS_RWKV7_ARGS_H_
namespace tecoops {
namespace ual {
namespace args {

struct Rwkv7ForwardArgs {
    const void* input;
    const void* initial;
    void* output;
    void* final;
    int steps;
    int heads;
};

struct Rwkv7DecodeArgs {
    const void* r;
    const void* decay;
    const void* k;
    const void* v;
    const void* kk;
    const void* a;
    void* cache;
    void* output;
    int heads;
};

struct Rwkv7MixArgs {
    const void* current;
    const void* previous;
    const void* weights;
    void* dest;
    int channels;
    void* next_shift;
};

struct Rwkv7PrefillMixArgs {
    const void* current;
    const void* previous;
    const void* weights;
    void* dest;
    int steps;
    int channels;
    int branches;
};

struct Rwkv7AdjustKvArgs {
    const void* k;
    const void* v;
    const void* a;
    const void* ka;
    const void* first;
    const void* gate;
    void* out_k;
    void* out_v;
    int channels;
};

struct Rwkv7PrepareKvArgs {
    const void* k;
    const void* v;
    const void* a;
    const void* ka;
    const void* first;
    const void* gate;
    const void* kk_weight;
    void* out_k;
    void* out_v;
    void* out_kk;
    int heads;
};

struct Rwkv7TimeMixOutputArgs {
    const void* wkv;
    const void* r;
    const void* k;
    const void* v;
    const void* rk;
    const void* gain;
    const void* weight;
    const void* bias;
    void* output;
    float eps;
    int heads;
};

struct Rwkv7FfnPointwiseArgs {
    const void* input;
    const void* old;
    const void* coeff;
    void* output;
    int channels;
    int mix;
    void* next_shift;
};

struct Rwkv7GateOutputsArgs {
    const void* w;
    const void* a;
    const void* v;
    const void* w0;
    const void* a0;
    const void* v0;
    void* decay;
    void* alpha;
    void* gate;
    int channels;
};
}  // namespace args
}  // namespace ual
}  // namespace tecoops
#endif  // TECO_UAL_ARGS_RWKV7_ARGS_H_

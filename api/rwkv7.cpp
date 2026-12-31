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


#include <algorithm>
#include <climits>
#include <optional>

#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_sdaa/sdaa_extension.h>

#include "interface/include/tecoops.h"

namespace {
void check_status(tecoopsStatus_t status) {
  TORCH_CHECK(status == TECOOPS_STATUS_SUCCESS, "RWKV7 SDAA error: ",
              tecoopsGetErrorString(status));
}

class Rwkv7Handle {
 public:
  Rwkv7Handle() { check_status(tecoopsCreate(&handle)); }
  ~Rwkv7Handle() { tecoopsDestroy(handle); }
  tecoopsHandle_t handle = nullptr;
};

tecoopsHandle_t current_handle() {
  thread_local Rwkv7Handle context;
  check_status(tecoopsSetStream(context.handle, torch::sdaa::getCurrentSDAAStream()));
  return context.handle;
}
}  // namespace

namespace {
void check_tensor(const at::Tensor& t,
                  const at::Tensor& input,
                  at::ScalarType dtype,
                  int64_t elements,
                  const char* name) {
  TORCH_CHECK(t.device() == input.device() &&
                  t.device().type() == c10::DeviceType::PrivateUse1 &&
                  t.scalar_type() == dtype && t.is_contiguous() &&
                  t.numel() == elements,
              "Invalid RWKV7 tensor: ",
              name);
}

void rwkv7_forward(const at::Tensor& input,
                   const at::Tensor& initial,
                   const at::Tensor& output,
                   const at::Tensor& final,
                   int64_t steps,
                   int64_t heads) {
  TORCH_CHECK(steps <= INT_MAX / 384 / std::max<int64_t>(heads, 1),
              "RWKV7 shape is too large");
  TORCH_CHECK(heads > 0 && heads <= INT_MAX, "Invalid RWKV7 heads");
  TORCH_CHECK(steps > 0 && steps <= INT_MAX, "Invalid RWKV7 steps");
  check_tensor(input, input, at::kFloat, steps * heads * 384, "input");
  check_tensor(initial, input, at::kFloat, heads * 4096, "initial");
  check_tensor(output, input, at::kFloat, steps * heads * 64, "output");
  check_tensor(final, input, at::kFloat, heads * 4096, "final");
  const c10::DeviceGuard guard(input.device());
  auto handle = current_handle();
  check_status(tecoopsRwkv7Forward(handle,
                                    input.const_data_ptr(),
                                    initial.const_data_ptr(),
                                    output.mutable_data_ptr(),
                                    final.mutable_data_ptr(),
                                    static_cast<int>(steps),
                                    static_cast<int>(heads)));
}

void rwkv7_decode(const at::Tensor& r,
                  const at::Tensor& decay,
                  const at::Tensor& k,
                  const at::Tensor& v,
                  const at::Tensor& kk,
                  const at::Tensor& a,
                  const at::Tensor& cache,
                  const at::Tensor& output,
                  int64_t heads) {
  TORCH_CHECK(heads > 0 && heads <= INT_MAX, "Invalid RWKV7 heads");
  check_tensor(r, r, at::kHalf, heads * 64, "r");
  check_tensor(decay, r, at::kHalf, heads * 64, "decay");
  check_tensor(k, r, at::kHalf, heads * 64, "k");
  check_tensor(v, r, at::kHalf, heads * 64, "v");
  check_tensor(kk, r, at::kHalf, heads * 64, "kk");
  check_tensor(a, r, at::kHalf, heads * 64, "a");
  check_tensor(cache, r, at::kFloat, heads * 4096, "cache");
  check_tensor(output, r, at::kHalf, heads * 64, "output");
  const c10::DeviceGuard guard(r.device());
  auto handle = current_handle();
  check_status(tecoopsRwkv7Decode(handle,
                                   r.const_data_ptr(),
                                   decay.const_data_ptr(),
                                   k.const_data_ptr(),
                                   v.const_data_ptr(),
                                   kk.const_data_ptr(),
                                   a.const_data_ptr(),
                                   cache.mutable_data_ptr(),
                                   output.mutable_data_ptr(),
                                   static_cast<int>(heads)));
}

void rwkv7_mix(const at::Tensor& current,
               const at::Tensor& previous,
               const at::Tensor& weights,
               const at::Tensor& dest,
               int64_t channels,
               const std::optional<at::Tensor>& next_shift) {
  TORCH_CHECK(channels > 0 && channels <= INT_MAX, "Invalid RWKV7 channels");
  check_tensor(current, current, at::kHalf, channels, "current");
  check_tensor(previous, current, at::kHalf, channels, "previous");
  check_tensor(weights, current, at::kHalf, 6 * channels, "weights");
  check_tensor(dest, current, at::kHalf, 6 * channels, "dest");
  if (next_shift)
    check_tensor(*next_shift, current, at::kHalf, channels, "next_shift");
  const c10::DeviceGuard guard(current.device());
  auto handle = current_handle();
  check_status(tecoopsRwkv7DecodeMix(
      handle,
      current.const_data_ptr(),
      previous.const_data_ptr(),
      weights.const_data_ptr(),
      dest.mutable_data_ptr(),
      static_cast<int>(channels),
      next_shift ? next_shift->mutable_data_ptr() : nullptr));
}

void rwkv7_prefill_mix(const at::Tensor& current,
                       const at::Tensor& previous,
                       const at::Tensor& weights,
                       const at::Tensor& dest) {
  TORCH_CHECK(current.dim() == 2, "RWKV7 prefill expects current [T, C]");
  const auto steps = current.size(0);
  const auto channels = current.size(1);
  TORCH_CHECK(channels > 0 && channels <= 4096 && channels % 64 == 0,
              "Invalid RWKV7 prefill channels");
  TORCH_CHECK(steps > 0 && steps <= INT_MAX / 6 / channels,
              "Invalid RWKV7 prefill steps");
  TORCH_CHECK(weights.dim() == 2 && weights.size(0) == 6 &&
                  weights.size(1) == channels && dest.dim() == 3 &&
                  dest.size(0) == 6 && dest.size(1) == steps &&
                  dest.size(2) == channels,
              "RWKV7 prefill expects weights [6, C] and dest [6, T, C]");
  check_tensor(current, current, at::kHalf, steps * channels, "current");
  check_tensor(previous, current, at::kHalf, channels, "previous");
  check_tensor(weights, current, at::kHalf, 6 * channels, "weights");
  check_tensor(dest, current, at::kHalf, 6 * steps * channels, "dest");
  const c10::DeviceGuard guard(current.device());
  check_status(tecoopsRwkv7PrefillMix(
      current_handle(), current.const_data_ptr(), previous.const_data_ptr(),
      weights.const_data_ptr(), dest.mutable_data_ptr(),
      static_cast<int>(steps), static_cast<int>(channels)));
}

void rwkv7_prefill_channel_mix(const at::Tensor& current,
                               const at::Tensor& previous,
                               const at::Tensor& weights,
                               const at::Tensor& dest) {
  TORCH_CHECK(current.dim() == 2, "RWKV7 Channel Mix expects current [T, C]");
  const auto steps = current.size(0);
  const auto channels = current.size(1);
  TORCH_CHECK(channels > 0 && channels <= 4096 && channels % 64 == 0,
              "Invalid RWKV7 Channel Mix channels");
  TORCH_CHECK(steps > 0 && steps <= INT_MAX / channels,
              "Invalid RWKV7 Channel Mix steps");
  TORCH_CHECK(previous.dim() == 1 && weights.dim() == 1 &&
                  dest.sizes() == current.sizes(),
              "RWKV7 Channel Mix expects previous and weights [C], dest [T, C]");
  check_tensor(current, current, at::kHalf, steps * channels, "current");
  check_tensor(previous, current, at::kHalf, channels, "previous");
  check_tensor(weights, current, at::kHalf, channels, "weights");
  check_tensor(dest, current, at::kHalf, steps * channels, "dest");
  const c10::DeviceGuard guard(current.device());
  check_status(tecoopsRwkv7PrefillChannelMix(
      current_handle(), current.const_data_ptr(), previous.const_data_ptr(),
      weights.const_data_ptr(), dest.mutable_data_ptr(),
      static_cast<int>(steps), static_cast<int>(channels)));
}

void rwkv7_adjust_kv(const at::Tensor& k,
                     const at::Tensor& v,
                     const at::Tensor& a,
                     const at::Tensor& ka,
                     const at::Tensor& first,
                     const at::Tensor& gate,
                     const at::Tensor& out_k,
                     const at::Tensor& out_v,
                     int64_t channels) {
  TORCH_CHECK(channels > 0 && channels <= INT_MAX, "Invalid RWKV7 channels");
  check_tensor(k, k, at::kHalf, channels, "k");
  check_tensor(v, k, at::kHalf, channels, "v");
  check_tensor(a, k, at::kHalf, channels, "a");
  check_tensor(ka, k, at::kHalf, channels, "ka");
  check_tensor(first, k, at::kHalf, channels, "first");
  check_tensor(gate, k, at::kHalf, channels, "gate");
  check_tensor(out_k, k, at::kHalf, channels, "out_k");
  check_tensor(out_v, k, at::kHalf, channels, "out_v");
  const c10::DeviceGuard guard(k.device());
  auto handle = current_handle();
  check_status(tecoopsRwkv7AdjustKv(handle,
                                     k.const_data_ptr(),
                                     v.const_data_ptr(),
                                     a.const_data_ptr(),
                                     ka.const_data_ptr(),
                                     first.const_data_ptr(),
                                     gate.const_data_ptr(),
                                     out_k.mutable_data_ptr(),
                                     out_v.mutable_data_ptr(),
                                     static_cast<int>(channels)));
}

void rwkv7_prepare_kv(const at::Tensor& k,
                      const at::Tensor& v,
                      const at::Tensor& a,
                      const at::Tensor& ka,
                      const at::Tensor& first,
                      const at::Tensor& gate,
                      const at::Tensor& kk_weight,
                      const at::Tensor& out_k,
                      const at::Tensor& out_v,
                      const at::Tensor& out_kk,
                      int64_t heads) {
  TORCH_CHECK(heads > 0 && heads <= INT_MAX, "Invalid RWKV7 heads");
  check_tensor(k, k, at::kHalf, heads * 64, "k");
  check_tensor(v, k, at::kHalf, heads * 64, "v");
  check_tensor(a, k, at::kHalf, heads * 64, "a");
  check_tensor(ka, k, at::kHalf, heads * 64, "ka");
  check_tensor(first, k, at::kHalf, heads * 64, "first");
  check_tensor(gate, k, at::kHalf, heads * 64, "gate");
  check_tensor(kk_weight, k, at::kHalf, heads * 64, "kk_weight");
  check_tensor(out_k, k, at::kHalf, heads * 64, "out_k");
  check_tensor(out_v, k, at::kHalf, heads * 64, "out_v");
  check_tensor(out_kk, k, at::kHalf, heads * 64, "out_kk");
  const c10::DeviceGuard guard(k.device());
  auto handle = current_handle();
  check_status(tecoopsRwkv7PrepareKv(handle,
                                      k.const_data_ptr(),
                                      v.const_data_ptr(),
                                      a.const_data_ptr(),
                                      ka.const_data_ptr(),
                                      first.const_data_ptr(),
                                      gate.const_data_ptr(),
                                      kk_weight.const_data_ptr(),
                                      out_k.mutable_data_ptr(),
                                      out_v.mutable_data_ptr(),
                                      out_kk.mutable_data_ptr(),
                                      static_cast<int>(heads)));
}

void rwkv7_time_mix_output(const at::Tensor& wkv,
                              const at::Tensor& r,
                              const at::Tensor& k,
                              const at::Tensor& v,
                              const at::Tensor& rk,
                              const at::Tensor& gain,
                              const at::Tensor& weight,
                              const at::Tensor& bias,
                              const at::Tensor& output,
                              double eps,
                              int64_t heads) {
  TORCH_CHECK(heads > 0 && heads <= INT_MAX, "Invalid RWKV7 heads");
  check_tensor(wkv, wkv, at::kHalf, heads * 64, "wkv");
  check_tensor(r, wkv, at::kHalf, heads * 64, "r");
  check_tensor(k, wkv, at::kHalf, heads * 64, "k");
  check_tensor(v, wkv, at::kHalf, heads * 64, "v");
  check_tensor(rk, wkv, at::kHalf, heads * 64, "rk");
  check_tensor(gain, wkv, at::kHalf, heads * 64, "gain");
  check_tensor(weight, wkv, at::kHalf, heads * 64, "weight");
  check_tensor(bias, wkv, at::kHalf, heads * 64, "bias");
  check_tensor(output, wkv, at::kHalf, heads * 64, "output");
  const c10::DeviceGuard guard(wkv.device());
  auto handle = current_handle();
  check_status(tecoopsRwkv7TimeMixOutput(handle,
                                              wkv.const_data_ptr(),
                                              r.const_data_ptr(),
                                              k.const_data_ptr(),
                                              v.const_data_ptr(),
                                              rk.const_data_ptr(),
                                              gain.const_data_ptr(),
                                              weight.const_data_ptr(),
                                              bias.const_data_ptr(),
                                              output.mutable_data_ptr(),
                                              static_cast<float>(eps),
                                              static_cast<int>(heads)));
}

void rwkv7_ffn_pointwise(const at::Tensor& input,
                         const std::optional<at::Tensor>& old,
                         const std::optional<at::Tensor>& coeff,
                         const at::Tensor& output,
                         int64_t channels,
                         int64_t mix,
                         const std::optional<at::Tensor>& next_shift) {
  TORCH_CHECK(mix >= 0 && mix <= INT_MAX, "Invalid RWKV7 mix");
  TORCH_CHECK(channels > 0 && channels <= INT_MAX, "Invalid RWKV7 channels");
  check_tensor(input, input, at::kHalf, channels, "input");
  if (old) check_tensor(*old, input, at::kHalf, channels, "old");
  if (coeff) check_tensor(*coeff, input, at::kHalf, channels, "coeff");
  check_tensor(output, input, at::kHalf, channels, "output");
  if (next_shift)
    check_tensor(*next_shift, input, at::kHalf, channels, "next_shift");
  const c10::DeviceGuard guard(input.device());
  auto handle = current_handle();
  check_status(tecoopsRwkv7FfnPointwise(
      handle,
      input.const_data_ptr(),
      old ? old->const_data_ptr() : nullptr,
      coeff ? coeff->const_data_ptr() : nullptr,
      output.mutable_data_ptr(),
      static_cast<int>(channels),
      static_cast<int>(mix),
      next_shift ? next_shift->mutable_data_ptr() : nullptr));
}

void rwkv7_gate_outputs(const at::Tensor& w,
                        const at::Tensor& a,
                        const at::Tensor& v,
                        const at::Tensor& w0,
                        const at::Tensor& a0,
                        const at::Tensor& v0,
                        const at::Tensor& decay,
                        const at::Tensor& alpha,
                        const at::Tensor& gate,
                        int64_t channels) {
  TORCH_CHECK(channels > 0 && channels <= INT_MAX, "Invalid RWKV7 channels");
  check_tensor(w, w, at::kHalf, channels, "w");
  check_tensor(a, w, at::kHalf, channels, "a");
  check_tensor(v, w, at::kHalf, channels, "v");
  check_tensor(w0, w, at::kHalf, channels, "w0");
  check_tensor(a0, w, at::kHalf, channels, "a0");
  check_tensor(v0, w, at::kHalf, channels, "v0");
  check_tensor(decay, w, at::kHalf, channels, "decay");
  check_tensor(alpha, w, at::kHalf, channels, "alpha");
  check_tensor(gate, w, at::kHalf, channels, "gate");
  const c10::DeviceGuard guard(w.device());
  auto handle = current_handle();
  check_status(tecoopsRwkv7GateOutputs(handle,
                                        w.const_data_ptr(),
                                        a.const_data_ptr(),
                                        v.const_data_ptr(),
                                        w0.const_data_ptr(),
                                        a0.const_data_ptr(),
                                        v0.const_data_ptr(),
                                        decay.mutable_data_ptr(),
                                        alpha.mutable_data_ptr(),
                                        gate.mutable_data_ptr(),
                                        static_cast<int>(channels)));
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(tecoops, ops) {
  ops.def(
      "rwkv7_forward(Tensor input, Tensor initial, Tensor(c!) output, "
      "Tensor(d!) final, int steps, int heads) -> ()");
  ops.impl("rwkv7_forward", c10::DispatchKey::PrivateUse1, &rwkv7_forward);
  ops.def(
      "rwkv7_decode(Tensor r, Tensor decay, Tensor k, Tensor v, Tensor kk, "
      "Tensor a, Tensor(g!) cache, Tensor(h!) output, int heads) -> ()");
  ops.impl("rwkv7_decode", c10::DispatchKey::PrivateUse1, &rwkv7_decode);
  ops.def(
      "rwkv7_mix(Tensor current, Tensor(s) previous, Tensor weights, "
      "Tensor(d!) dest, int channels, Tensor(s!)? next_shift) -> ()");
  ops.impl("rwkv7_mix", c10::DispatchKey::PrivateUse1, &rwkv7_mix);
  ops.def(
      "rwkv7_prefill_mix(Tensor current, Tensor previous, Tensor weights, "
      "Tensor(d!) dest) -> ()");
  ops.impl("rwkv7_prefill_mix", c10::DispatchKey::PrivateUse1, &rwkv7_prefill_mix);
  ops.def("rwkv7_prefill_channel_mix(Tensor current, Tensor previous, "
          "Tensor weights, Tensor(d!) dest) -> ()");
  ops.impl("rwkv7_prefill_channel_mix", c10::DispatchKey::PrivateUse1,
           &rwkv7_prefill_channel_mix);
  ops.def(
      "rwkv7_adjust_kv(Tensor k, Tensor v, Tensor a, Tensor ka, Tensor first, "
      "Tensor gate, Tensor(g!) out_k, Tensor(h!) out_v, int channels) -> ()");
  ops.impl("rwkv7_adjust_kv", c10::DispatchKey::PrivateUse1, &rwkv7_adjust_kv);
  ops.def(
      "rwkv7_prepare_kv(Tensor k, Tensor v, Tensor a, Tensor ka, Tensor first, "
      "Tensor gate, Tensor kk_weight, Tensor(h!) out_k, Tensor(i!) out_v, "
      "Tensor(j!) out_kk, int heads) -> ()");
  ops.impl("rwkv7_prepare_kv", c10::DispatchKey::PrivateUse1, &rwkv7_prepare_kv);
  ops.def(
      "rwkv7_time_mix_output(Tensor wkv, Tensor r, Tensor k, Tensor v, "
      "Tensor rk, Tensor gain, Tensor weight, Tensor bias, Tensor(i!) output, "
      "float eps, int heads) -> ()");
  ops.impl("rwkv7_time_mix_output",
           c10::DispatchKey::PrivateUse1,
           &rwkv7_time_mix_output);
  ops.def(
      "rwkv7_ffn_pointwise(Tensor input, Tensor(s)? old, Tensor? coeff, "
      "Tensor(d!) output, int channels, int mix, Tensor(s!)? next_shift) -> "
      "()");
  ops.impl("rwkv7_ffn_pointwise", c10::DispatchKey::PrivateUse1, &rwkv7_ffn_pointwise);
  ops.def(
      "rwkv7_gate_outputs(Tensor w, Tensor a, Tensor v, Tensor w0, Tensor a0, "
      "Tensor v0, Tensor(g!) decay, Tensor(h!) alpha, Tensor(i!) gate, int "
      "channels) -> ()");
  ops.impl("rwkv7_gate_outputs", c10::DispatchKey::PrivateUse1, &rwkv7_gate_outputs);
}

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

#include "zoo/teco/rwkv7/rwkv7.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "common/half.hpp"

namespace optest {
namespace {
using Op = testpt::Rwkv7Param;
using Half = half_float::half;
constexpr int H = 8, D = 64, C = H * D, T = 9;
constexpr float eps = 1e-5f;
// SDAA flushes subnormal FP16 intermediates at the operation boundary.
float fp16(float x) {
    float rounded = static_cast<float>(Half(x));
    return std::abs(rounded) < std::ldexp(1.f, -14) ? 0.f : rounded;
}
float sigmoid(float x) {
    return fp16(1.f / (1.f + std::exp(-fp16(x))));
}
}  // namespace

// Fixed fixtures: a full 8-token tile plus a tail, and one TP8 shard.
void Rwkv7Executor::paramCheck() {
    const auto& param = parser_->getProtoNode()->tecokernel_param();
    if (!param.has_rwkv7_param() || !param.rwkv7_param().has_operation())
        throw std::invalid_argument("Missing RWKV7 operation");
    op_ = param.rwkv7_param().operation();
    auto check = [&](std::vector<int> in, std::vector<int> out) {
        auto check_list = [&](const std::vector<MetaTensor>& tensors, const std::vector<int>& sizes,
                              bool output) {
            if (tensors.size() != sizes.size())
                throw std::invalid_argument("RWKV7 tensor count");
            for (size_t i = 0; i < tensors.size(); ++i) {
                const auto& t = tensors[i];
                bool state = op_ == Op::DECODE && i == (output ? 1 : 6);
                auto dtype =
                    (state || op_ == Op::FORWARD) ? testpt::DTYPE_FLOAT : testpt::DTYPE_HALF;
                if (t.dtype != dtype || t.total_count != sizes[i] || t.shape_count != sizes[i] ||
                    t.inplace != (output && state ? 6 : -1))
                    throw std::invalid_argument("Invalid RWKV7 fixture tensor");
            }
        };
        check_list(parser_->inputs(), in, false);
        check_list(parser_->outputs(), out, true);
    };
    switch (op_) {
        case Op::FORWARD:
            return check({T * C * 6, C * D}, {T * C, C * D});
        case Op::DECODE:
            return check({C, C, C, C, C, C, C * D}, {C, C * D});
        case Op::MIX:
            return check({C, C, 6 * C}, {6 * C, C});
        case Op::PREFILL_MIX:
            return check({T * C, C, 6 * C}, {6 * T * C});
        case Op::PREFILL_CHANNEL_MIX:
            return check({T * C, C, C}, {T * C});
        case Op::ADJUST_KV:
            return check({C, C, C, C, C, C}, {C, C});
        case Op::PREPARE_KV:
            return check({C, C, C, C, C, C, C}, {C, C, C});
        case Op::TIME_MIX_OUTPUT:
            return check({C, C, C, C, C, C, C, C}, {C});
        case Op::FFN_MIX:
            return check({C, C, C}, {C, C});
        case Op::FFN_RELU:
            return check({C}, {C});
        case Op::GATE_OUTPUTS:
            return check({C, C, C, C, C, C}, {C, C, C});
        default:
            throw std::invalid_argument("Unknown RWKV7 operation");
    }
}

void Rwkv7Executor::compute() {
    const auto& x = dev_input;
    const auto& y = dev_output;
    tecoopsStatus_t status;
    switch (op_) {
        case Op::FORWARD:
            status = tecoopsRwkv7Forward(handle_, x[0], x[1], y[0], y[1], T, H);
            break;
        case Op::DECODE:
            status = tecoopsRwkv7Decode(handle_, x[0], x[1], x[2], x[3], x[4], x[5], x[6], y[0], H);
            break;
        case Op::MIX:
            status = tecoopsRwkv7DecodeMix(handle_, x[0], x[1], x[2], y[0], C, y[1]);
            break;
        case Op::PREFILL_MIX:
            status = tecoopsRwkv7PrefillMix(handle_, x[0], x[1], x[2], y[0], T, C);
            break;
        case Op::PREFILL_CHANNEL_MIX:
            status = tecoopsRwkv7PrefillChannelMix(handle_, x[0], x[1], x[2], y[0], T, C);
            break;
        case Op::ADJUST_KV:
            status =
                tecoopsRwkv7AdjustKv(handle_, x[0], x[1], x[2], x[3], x[4], x[5], y[0], y[1], C);
            break;
        case Op::PREPARE_KV:
            status = tecoopsRwkv7PrepareKv(handle_, x[0], x[1], x[2], x[3], x[4], x[5], x[6], y[0],
                                           y[1], y[2], H);
            break;
        case Op::TIME_MIX_OUTPUT:
            status = tecoopsRwkv7TimeMixOutput(handle_, x[0], x[1], x[2], x[3], x[4], x[5], x[6],
                                               x[7], y[0], eps, H);
            break;
        case Op::FFN_MIX:
            status = tecoopsRwkv7FfnPointwise(handle_, x[0], x[1], x[2], y[0], C, 1, y[1]);
            break;
        case Op::FFN_RELU:
            status = tecoopsRwkv7FfnPointwise(handle_, x[0], nullptr, nullptr, y[0], C, 0, nullptr);
            break;
        case Op::GATE_OUTPUTS:
            status = tecoopsRwkv7GateOutputs(handle_, x[0], x[1], x[2], x[3], x[4], x[5], y[0],
                                             y[1], y[2], C);
            break;
        default:
            throw std::invalid_argument("Unknown RWKV7 operation");
    }
    if (status != TECOOPS_STATUS_SUCCESS)
        throw std::runtime_error(tecoopsGetErrorString(status));
}

void Rwkv7Executor::recurrence(bool decode) {
    auto* state = static_cast<float*>(baseline_output[1]);
    auto* initial = static_cast<const float*>(baseline_input[decode ? 6 : 1]);
    std::copy_n(initial, C * D, state);
    for (int t = 0; t < (decode ? 1 : T); ++t) {
        for (int h = 0; h < H; ++h) {
            auto x = [&](int slot, int j) -> float {
                if (decode)
                    return static_cast<Half*>(baseline_input[slot])[h * D + j];
                return static_cast<float*>(baseline_input[0])[((t * H + h) * 6 + slot) * D + j];
            };
            for (int i = 0; i < D; ++i) {
                float* row = state + (h * D + i) * D;
                float corr = 0, value = 0;
                for (int j = 0; j < D; ++j)
                    corr -= row[j] * x(4, j);
                for (int j = 0; j < D; ++j) {
                    row[j] = row[j] * x(1, j) + corr * (x(4, j) * x(5, j)) + x(3, i) * x(2, j);
                    value += row[j] * x(0, j);
                }
                if (decode)
                    static_cast<Half*>(baseline_output[0])[h * D + i] = Half(value);
                else
                    static_cast<float*>(baseline_output[0])[t * C + h * D + i] = value;
            }
        }
    }
}

void Rwkv7Executor::cpuCompute() {
    auto x = [&](int slot, int i) -> float { return static_cast<Half*>(baseline_input[slot])[i]; };
    auto put = [&](int slot, int i, float v) {
        static_cast<Half*>(baseline_output[slot])[i] = Half(v);
    };
    if (op_ == Op::FORWARD || op_ == Op::DECODE)
        return recurrence(op_ == Op::DECODE);
    if (op_ == Op::MIX || op_ == Op::PREFILL_MIX || op_ == Op::PREFILL_CHANNEL_MIX ||
        op_ == Op::FFN_MIX) {
        int steps = (op_ == Op::MIX || op_ == Op::FFN_MIX) ? 1 : T;
        int branches = (op_ == Op::MIX || op_ == Op::PREFILL_MIX) ? 6 : 1;
        for (int i = 0; i < steps * C; ++i) {
            float prev = i < C ? x(1, i) : x(0, i - C);
            float delta = fp16(prev - x(0, i));
            for (int b = 0; b < branches; ++b)
                put(0, b * steps * C + i, x(0, i) + fp16(delta * x(2, b * C + i % C)));
            if (steps == 1)
                put(1, i, x(0, i));
        }
        return;
    }
    for (int base = 0; base < C; base += D) {
        float mean = 0, variance = 0, bonus = 0, norm = 0;
        if (op_ == Op::TIME_MIX_OUTPUT) {
            for (int i = base; i < base + D; ++i) {
                mean += x(0, i);
                bonus += fp16(fp16(x(1, i) * x(2, i)) * x(4, i));
            }
            mean /= D;
            for (int i = base; i < base + D; ++i)
                variance += (x(0, i) - mean) * (x(0, i) - mean);
        }
        if (op_ == Op::PREPARE_KV) {
            for (int i = base; i < base + D; ++i) {
                float k = fp16(x(0, i) * x(6, i));
                norm += k * k;
            }
            norm = fp16(std::sqrt(norm));
        }
        for (int i = base; i < base + D; ++i) {
            if (op_ == Op::TIME_MIX_OUTPUT) {
                float n = (x(0, i) - mean) / std::sqrt(variance / D + eps);
                float y = fp16(n * x(6, i) + x(7, i));
                put(0, i, fp16(y + fp16(fp16(bonus) * x(3, i))) * x(5, i));
            } else if (op_ == Op::PREPARE_KV || op_ == Op::ADJUST_KV) {
                put(0, i, x(0, i) * fp16(1 + fp16(fp16(x(2, i) - 1) * x(3, i))));
                put(1, i, x(1, i) + fp16(fp16(x(4, i) - x(1, i)) * x(5, i)));
                if (op_ == Op::PREPARE_KV)
                    put(2, i, fp16(x(0, i) * x(6, i)) / norm);
            } else if (op_ == Op::FFN_RELU) {
                float v = std::max(0.f, x(0, i));
                put(0, i, v * v);
            } else if (op_ == Op::GATE_OUTPUTS) {
                put(0, i, std::exp(fp16(-0.60653066f * sigmoid(x(0, i) + x(3, i)))));
                put(1, i, sigmoid(x(1, i) + x(4, i)));
                put(2, i, sigmoid(x(2, i) + x(5, i)));
            }
        }
    }
}
}  // namespace optest

// BSD 3-Clause License
//
// Copyright (c) 2024, Tecorigin Co., Ltd.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its contributors
//    may be used to endorse or promote products derived from this software
//    without specific prior written permission.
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

#ifndef TEST_PROTO_PARSE_NODE_H_
#define TEST_PROTO_PARSE_NODE_H_

#include <climits>
#include <google/protobuf/io/coded_stream.h>
#include "optest.pb.h"

namespace testpt {

inline bool parseBinaryNode(google::protobuf::io::ZeroCopyInputStream *input, Node *node) {
    google::protobuf::io::CodedInputStream coded(input);
    coded.SetTotalBytesLimit(INT_MAX);
    // A legacy MSDA marker parses as an uninitialized RWKV7 message.
    // Defer required-field checks only until that exact marker is migrated.
    if (!node->ParsePartialFromCodedStream(&coded) || !coded.ConsumedEntireMessage()) {
        return false;
    }
    const auto &params = node->tecokernel_param();
    if (node->op_name() == "ms_deform_attn_forward" && params.has_rwkv7_param() &&
        params.rwkv7_param().ByteSizeLong() == 0 && !params.has_ms_deform_attn_forward_param() &&
        !params.has_ms_deform_attn_backward_param()) {
        auto *kernel = node->mutable_tecokernel_param();
        kernel->clear_rwkv7_param();
        kernel->mutable_ms_deform_attn_forward_param();
    }
    return node->IsInitialized();
}

}  // namespace testpt

#endif  // TEST_PROTO_PARSE_NODE_H_

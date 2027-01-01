#!/usr/bin/env python3
# BSD 3- Clause License Copyright (c) 2024, Tecorigin Co., Ltd. All rights
# reserved.
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
# Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
# Neither the name of the copyright holder nor the names of its contributors
# may be used to endorse or promote products derived from this software
# without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION)
# HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
# STRICT LIABILITY,OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)  ARISING IN ANY
# WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY
# OF SUCH DAMAGE.

"""Run after generating test_proto bindings with generate.sh."""

from pathlib import Path
import tempfile
import unittest

from google.protobuf.message import DecodeError

from tecoalNode import optest, readNodeFrom


class TestMsdaProto(unittest.TestCase):
    def read_node(self, node):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.pb"
            path.write_bytes(node.SerializePartialToString())
            return readNodeFrom(str(path)).tecokernel_param

    def read_case(self, op_name, kernel_bytes):
        node = optest.Node(op_name=op_name)
        node.tecokernel_param.ParseFromString(kernel_bytes)
        return self.read_node(node)

    def test_legacy_forward_moves_only_the_empty_marker(self):
        # These bytes use the original wire tags, independent of the current schema.
        params = self.read_case("ms_deform_attn_forward", b"\x3a\x00")
        self.assertTrue(params.HasField("ms_deform_attn_forward_param"))
        self.assertFalse(params.HasField("rwkv7_param"))
        self.assertEqual(params.SerializeToString(), b"\x4a\x00")

    def test_stable_wire_tags(self):
        for op_name, wire in [
            ("rwkv7", b"\x3a\x02\x08\x00"),  # required FORWARD = 0
            ("ms_deform_attn_backward", b"\x42\x00"),
            ("ms_deform_attn_forward", b"\x4a\x00"),
        ]:
            with self.subTest(op_name=op_name):
                params = self.read_case(op_name, wire)
                self.assertTrue(params.HasField(op_name + "_param"))
                self.assertEqual(params.SerializeToString(), wire)

    def test_missing_tensor_fields_still_fail_after_migration(self):
        node = optest.Node(op_name="ms_deform_attn_forward")
        node.tecokernel_param.ParseFromString(b"\x3a\x00")
        node.input.add()
        with self.assertRaises(DecodeError):
            self.read_node(node)

    def test_invalid_field_seven_is_not_repaired(self):
        for op_name, wire in [
            ("rwkv7", b"\x3a\x00"),
            ("ms_deform_attn_backward", b"\x3a\x00"),
            ("ms_deform_attn_forward", b"\x3a\x02\x10\x01"),  # unknown payload
            ("ms_deform_attn_forward", b"\x3a\x00\x4a\x00"),  # conflicting markers
            ("ms_deform_attn_forward", b"\x3a\x00\x42\x00"),
        ]:
            with self.subTest(op_name=op_name, wire=wire):
                with self.assertRaises(DecodeError):
                    self.read_case(op_name, wire)


if __name__ == "__main__":
    unittest.main()

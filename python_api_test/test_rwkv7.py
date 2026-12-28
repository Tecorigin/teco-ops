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
"""RWKV7 operators must preserve state across SDAAGraph replays."""

import unittest

import torch
import torch_sdaa  # noqa: F401  # Register SDAA even when backend autoload is disabled.

# unittest imports the package from the repo root, while CI executes this file directly.
if __package__:
    from . import _bootstrap  # noqa: F401
else:
    import _bootstrap  # noqa: F401

import tecoops

# The SDAA half-precision kernels may flush subnormal results to zero.
FP16_MIN_NORMAL = torch.finfo(torch.float16).tiny


class TestRWKV7(unittest.TestCase):
    def test_rwkv7_decode_state_graph(self):
        device = "sdaa:0"
        heads = 8
        shape = (heads, 64)
        rng = torch.Generator().manual_seed(21)
        r, k, v, kk, a = [
            (0.02 + torch.rand(shape, generator=rng) * 0.05).half().to(device)
            for _ in range(5)
        ]
        decay = torch.full(shape, 0.75, dtype=torch.float16, device=device)
        cache = torch.zeros((heads, 64, 64), dtype=torch.float32, device=device)
        output = torch.empty_like(r)
        stream = torch.sdaa.Stream()
        stream.wait_stream(torch.sdaa.current_stream())
        with torch.sdaa.stream(stream):
            tecoops.rwkv7_decode(r, decay, k, v, kk, a, cache, output, heads)
        torch.sdaa.synchronize()
        graph = torch.sdaa.SDAAGraph()
        with torch.sdaa.graph(graph, stream=stream):
            tecoops.rwkv7_decode(r, decay, k, v, kk, a, cache, output, heads)

        cache.zero_()
        torch.sdaa.synchronize()
        expected = torch.zeros_like(cache, device="cpu")
        r_ref, decay_ref, k_ref, v_ref, kk_ref, a_ref = (
            x.cpu().float() for x in (r, decay, k, v, kk, a)
        )
        for _ in range(8):
            graph.replay()
            torch.sdaa.synchronize()
            correction = -(expected * kk_ref[:, None]).sum(dim=-1)
            expected = (
                expected * decay_ref[:, None]
                + correction[:, :, None] * (kk_ref * a_ref)[:, None]
                + v_ref[:, :, None] * k_ref[:, None]
            )
            readout = (expected * r_ref[:, None]).sum(dim=-1)
            torch.testing.assert_close(cache.cpu(), expected, rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(output.cpu(), readout.half(), rtol=1e-3, atol=1e-6)

    def test_rwkv7_mix_updates_previous(self):
        rng = torch.Generator().manual_seed(22)
        current = torch.rand(4096, generator=rng, dtype=torch.float16)
        previous = torch.rand(4096, generator=rng, dtype=torch.float16)
        weights = torch.rand((6, 4096), generator=rng, dtype=torch.float16)
        current, previous, weights = (x.to("sdaa:0") for x in (current, previous, weights))
        expected = current + weights * (previous - current)
        out = torch.empty_like(weights)
        tecoops.rwkv7_mix(current, previous, weights, out, 4096, previous)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        torch.testing.assert_close(previous, current, rtol=0, atol=0)

    def test_rwkv7_prefill_mix_preserves_fp16_rounding(self):
        rng = torch.Generator().manual_seed(23)
        device = "sdaa:0"
        steps, channels = 129, 4096  # Exercise a partial tile and another SPE pass.
        weights = (torch.randn((6, channels), generator=rng) * 0.4).half().to(device)
        for scale in (1.0, 1e-4, 1e-5):
            current = (torch.randn((steps, channels), generator=rng) * scale).half().to(device)
            previous = (torch.randn((1, channels), generator=rng) * scale).half().to(device)
            previous_before = previous.cpu()
            delta = torch.cat((previous, current[:-1])) - current
            expected = torch.stack([current + coeff * delta for coeff in weights])
            out = current.new_empty((6, steps, channels))
            tecoops.rwkv7_prefill_mix(current, previous, weights, out)
            self.assertTrue(torch.equal(out.cpu().view(torch.int16), expected.cpu().view(torch.int16)))
            self.assertTrue(torch.equal(previous.cpu().view(torch.int16), previous_before.view(torch.int16)))

    def test_rwkv7_forward_multi_token_3_8(self):
        self._check_forward_multi_token(3, 8)

    def test_rwkv7_forward_multi_token_19_8(self):
        self._check_forward_multi_token(19, 8)

    def test_rwkv7_forward_multi_token_3_4(self):
        self._check_forward_multi_token(3, 4)

    def _check_forward_multi_token(self, steps, heads):
        rng = torch.Generator().manual_seed(31)
        packed = torch.rand((steps, heads, 6, 64), generator=rng) * 0.1
        packed[:, :, 1] += 0.75
        initial = torch.rand((heads, 64, 64), generator=rng) * 0.02
        expected_state = initial.clone()
        expected_output = []
        for token in packed:
            r, decay, k, v, kk, alpha = token.unbind(dim=1)
            correction = -(expected_state * kk[:, None]).sum(dim=-1)
            expected_state = (
                expected_state * decay[:, None]
                + correction[:, :, None] * (kk * alpha)[:, None]
                + v[:, :, None] * k[:, None]
            )
            expected_output.append((expected_state * r[:, None]).sum(dim=-1))
        device = "sdaa:0"
        out = torch.empty((steps, heads, 64), device=device)
        state = torch.empty_like(initial, device=device)
        tecoops.rwkv7_forward(packed.to(device), initial.to(device), out, state, steps, heads)
        torch.testing.assert_close(state.cpu(), expected_state, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(out.cpu(), torch.stack(expected_output), rtol=1e-5, atol=1e-7)

    def test_rwkv7_kv(self):
        heads = 8
        shape = (heads, 64)
        rng = torch.Generator().manual_seed(32)
        k, v, a, ka, first, gate, kk_weight = [
            torch.rand(shape, generator=rng).half() for _ in range(7)
        ]
        expected_k = k * (1 + (a - 1) * ka)
        expected_v = v + (first - v) * gate
        expected_kk = torch.nn.functional.normalize(k * kk_weight, dim=-1)
        device = "sdaa:0"
        args = tuple(x.to(device) for x in (k, v, a, ka, first, gate, kk_weight))
        out_k, out_v, out_kk = [torch.empty(shape, device=device, dtype=k.dtype) for _ in range(3)]
        tecoops.rwkv7_adjust_kv(*args[:6], out_k, out_v, heads * 64)
        torch.testing.assert_close(out_k.cpu(), expected_k, rtol=0, atol=0)
        torch.testing.assert_close(out_v.cpu(), expected_v, rtol=0, atol=0)
        tecoops.rwkv7_prepare_kv(*args, out_k, out_v, out_kk, heads)
        torch.testing.assert_close(out_k.cpu(), expected_k, rtol=0, atol=0)
        torch.testing.assert_close(out_v.cpu(), expected_v, rtol=0, atol=0)
        torch.testing.assert_close(out_kk.cpu(), expected_kk, rtol=1e-3, atol=FP16_MIN_NORMAL)

    def test_rwkv7_time_mix_output(self):
        heads = 8
        rng = torch.Generator().manual_seed(33)
        y, r, k, v, rk, gain, weight, bias = [
            (torch.rand((heads, 64), generator=rng) * 0.2).half() for _ in range(8)
        ]
        eps = 1e-5
        norm = torch.nn.functional.group_norm(
            y.reshape(1, -1), heads, weight.flatten(), bias.flatten(), eps
        ).reshape_as(y)
        expected = (norm + (r * k * rk).sum(dim=-1, keepdim=True) * v) * gain
        args = tuple(x.to("sdaa:0") for x in (y, r, k, v, rk, gain, weight, bias))
        out = torch.empty_like(args[0])
        tecoops.rwkv7_time_mix_output(*args, out, eps, heads)
        torch.testing.assert_close(out.cpu(), expected, rtol=2e-3, atol=FP16_MIN_NORMAL)

    def test_rwkv7_prefill_time_mix_matches_small_calls_256(self):
        self._check_prefill_time_mix_matches_small_calls(256)

    def test_rwkv7_prefill_time_mix_matches_small_calls_264(self):
        self._check_prefill_time_mix_matches_small_calls(264)

    def _check_prefill_time_mix_matches_small_calls(self, heads):
        rng = torch.Generator().manual_seed(35)
        inputs = tuple(
            (torch.randn((heads, 64), generator=rng) * 0.25).half().to("sdaa:0")
            for _ in range(8)
        )
        output = torch.empty_like(inputs[0])
        reference = torch.empty_like(output)
        eps = 0.00064
        tecoops.rwkv7_time_mix_output(*inputs, output, eps, heads)
        for start in range(0, heads, 128):
            stop = min(start + 128, heads)
            tecoops.rwkv7_time_mix_output(
                *(tensor[start:stop] for tensor in inputs),
                reference[start:stop], eps, stop - start,
            )
        self.assertTrue(torch.equal(output.cpu().view(torch.int16), reference.cpu().view(torch.int16)))

    def test_rwkv7_ffn_pointwise(self):
        channels = 2048
        rng = torch.Generator().manual_seed(34)
        x, prev, weight = [
            (torch.rand(channels, generator=rng) - 0.5).half() for _ in range(3)
        ]
        expected = x + (prev - x) * weight
        x_dev, prev_dev, weight_dev = (value.to("sdaa:0") for value in (x, prev, weight))
        out = torch.empty_like(x_dev)
        tecoops.rwkv7_ffn_pointwise(x_dev, prev_dev, weight_dev, out, channels, 1, prev_dev)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(prev_dev.cpu(), x, rtol=0, atol=0)
        tecoops.rwkv7_ffn_pointwise(x_dev, None, None, out, channels, 0, None)
        torch.testing.assert_close(out.cpu(), x.relu().square(), rtol=0, atol=FP16_MIN_NORMAL)

    def test_rwkv7_gate_outputs(self):
        channels = 512
        rng = torch.Generator().manual_seed(35)
        args = [(torch.rand(channels, generator=rng) - 0.5).half() for _ in range(6)]
        w, a, v, w0, a0, v0 = args
        expected = ((-0.6065306597126334 * (w + w0).sigmoid()).exp(),
                    (a + a0).sigmoid(), (v + v0).sigmoid())
        args_dev = tuple(value.to("sdaa:0") for value in args)
        outputs = [torch.empty_like(args_dev[0]) for _ in range(3)]
        tecoops.rwkv7_gate_outputs(*args_dev, *outputs, channels)
        for actual, ref in zip(outputs, expected):
            torch.testing.assert_close(actual.cpu(), ref, rtol=1e-3, atol=1e-5)

    def test_rwkv7_prefill_channel_mix_preserves_fp16_rounding(self):
        steps, channels = 129, 4096
        rng = torch.Generator().manual_seed(143)
        device = "sdaa:0"
        coeff = (torch.randn(channels, generator=rng) * 0.3).half().to(device)
        for scale in (1.0, 0.0001):
            x = (torch.randn((steps, channels), generator=rng) * scale).half().to(device)
            previous = (torch.randn(channels, generator=rng) * scale).half().to(device)
            previous_before = previous.cpu()
            delta = torch.cat((previous[None], x[:-1])) - x
            expected = x + coeff * delta
            out = torch.empty_like(x)
            tecoops.rwkv7_prefill_channel_mix(x, previous, coeff, out)
            self.assertTrue(torch.equal(out.cpu().view(torch.int16), expected.cpu().view(torch.int16)))
            self.assertTrue(torch.equal(previous.cpu().view(torch.int16), previous_before.view(torch.int16)))


if __name__ == "__main__":
    unittest.main(verbosity=2)

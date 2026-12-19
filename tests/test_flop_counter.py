"""Small inference batches only; no data files, downloads or DataLoader workers."""

import unittest

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode, flop_registry

from src.shared.flop_counter import ExtendedFlopCounterMode


class ExtendedFlopCounterTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def count(self, fn):
        with torch.no_grad(), ExtendedFlopCounterMode(display=False) as counter:
            output = fn()
        self.assertEqual(counter.get_total_flops(), counter.get_breakdown()["total_flops"])
        return counter, output

    def test_original_formulas_and_global_registry_are_preserved(self):
        original = dict(flop_registry)
        baseline = FlopCounterMode(display=False)
        extended = ExtendedFlopCounterMode(display=False)
        for operator, formula in baseline.flop_registry.items():
            self.assertIs(extended.flop_registry[operator], formula)
        self.assertEqual(flop_registry, original)

        linear = nn.Linear(16, 32).eval()
        counter, _ = self.count(lambda: linear(torch.ones(1, 5, 16)))
        self.assertEqual(counter.get_breakdown(), {"pytorch_flops": 5120, "additional_flops": 160, "total_flops": 5280})

    def test_broadcast_arithmetic_ignores_integer_bookkeeping(self):
        x, y = torch.ones(2, 3), torch.ones(3)
        counter, _ = self.count(lambda: (x + y) * 2)
        self.assertEqual(counter.get_total_flops(), 12)
        counter, _ = self.count(lambda: torch.ones(2, 3, dtype=torch.int64) + 2)
        self.assertEqual(counter.get_total_flops(), 0)
        counter, _ = self.count(lambda: torch.add(x, y, alpha=2))
        self.assertEqual(counter.get_total_flops(), 12)

    def test_activations_count_fused_and_composed_forms_once(self):
        x = torch.randn(2, 4)
        cases = [(lambda: F.relu(x), 8), (lambda: F.gelu(x), 40),
                 (lambda: F.gelu(x, approximate="tanh"), 72),
                 (lambda: x * torch.sigmoid(1.702*x), 48), (lambda: F.silu(x), 40)]
        for fn, expected in cases:
            with self.subTest(expected=expected):
                counter, _ = self.count(fn)
                self.assertEqual(counter.get_total_flops(), expected)

    def test_softmax_and_log_softmax(self):
        x = torch.randn(2, 4)
        counter, _ = self.count(lambda: F.softmax(x, dim=-1))
        self.assertEqual(counter.get_total_flops(), 36)
        counter, _ = self.count(lambda: F.log_softmax(x, dim=-1))
        self.assertEqual(counter.get_total_flops(), 38)
        counter, _ = self.count(lambda: F.softmax(torch.tensor(1.0), dim=-1))
        self.assertEqual(counter.get_total_flops(), 3)
        counter, _ = self.count(lambda: F.softmax(torch.empty(2, 0), dim=-1))
        self.assertEqual(counter.get_total_flops(), 0)

    def test_layer_norm_with_and_without_affine(self):
        x = torch.randn(2, 4)
        counter, _ = self.count(lambda: F.layer_norm(x, (4,)))
        self.assertEqual(counter.get_total_flops(), 44)
        norm = nn.LayerNorm(4).eval()
        counter, _ = self.count(lambda: norm(x))
        self.assertEqual(counter.get_total_flops(), 60)

        def expanded_norm():
            centered = x - x.mean(dim=-1, keepdim=True)
            variance = (centered * centered).mean(dim=-1, keepdim=True)
            return centered * torch.rsqrt(variance + norm.eps) * norm.weight + norm.bias

        expanded_counter, expanded_output = self.count(expanded_norm)
        self.assertEqual(expanded_counter.get_total_flops(), counter.get_total_flops())
        torch.testing.assert_close(expanded_output, norm(x))

    def test_reductions_and_l2_normalization(self):
        x = torch.randn(2, 4)
        counter, _ = self.count(lambda: x.sum(dim=-1))
        self.assertEqual(counter.get_total_flops(), 6)
        counter, _ = self.count(lambda: x.mean(dim=-1))
        self.assertEqual(counter.get_total_flops(), 8)
        counter, _ = self.count(lambda: F.normalize(x, dim=-1))
        self.assertEqual(counter.get_total_flops(), 26)
        with self.assertRaises(NotImplementedError):
            self.count(lambda: torch.linalg.vector_norm(x, ord=1, dim=-1))

    def test_addmm_epilogue_does_not_recount_matrix_product(self):
        bias, left, right = torch.ones(4), torch.ones(2, 3), torch.ones(3, 4)
        for kwargs, expected in [({}, 56), ({"beta": 0}, 48), ({"beta": 2, "alpha": 3}, 72)]:
            with self.subTest(kwargs=kwargs):
                counter, _ = self.count(lambda: torch.addmm(bias, left, right, **kwargs))
                self.assertEqual(counter.get_breakdown()["pytorch_flops"], 48)
                self.assertEqual(counter.get_total_flops(), expected)

        a, b = left.expand(2, -1, -1).contiguous(), right.expand(2, -1, -1).contiguous()
        counter, _ = self.count(lambda: torch.baddbmm(torch.ones(2, 2, 4), a, b))
        self.assertEqual(counter.get_breakdown()["pytorch_flops"], 96)
        self.assertEqual(counter.get_total_flops(), 112)

    def test_convolution_bias_is_added_once(self):
        conv = nn.Conv2d(1, 2, 3).eval()
        counter, _ = self.count(lambda: conv(torch.ones(1, 1, 4, 4)))
        self.assertEqual(counter.get_breakdown(), {"pytorch_flops": 144, "additional_flops": 8, "total_flops": 152})

    def test_native_self_attention_is_counted_without_changing_output(self):
        attention = nn.MultiheadAttention(8, 2, dropout=0, batch_first=True).eval().requires_grad_(False)
        x = torch.randn(1, 3, 8)
        previous = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.backends.mha.set_fastpath_enabled(True)
            with torch.no_grad():
                expected_output = attention(x, x, x, need_weights=False)[0]
            counter, (output, _) = self.count(lambda: attention(x, x, x, need_weights=False))
            torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
            native = torch.ops.aten._native_multi_head_attention
            self.assertEqual(counter.get_flop_counts()["Global"][native], 2016)
        finally:
            torch.backends.mha.set_fastpath_enabled(previous)

    def test_cpu_fused_sdpa_adds_matrix_product_only_when_missing(self):
        q, k, v = torch.randn(1, 2, 3, 4), torch.randn(1, 2, 5, 4), torch.randn(1, 2, 5, 4)
        fn = lambda: torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(q, k, v, 0.0, False)
        counter, (output, _) = self.count(fn)
        self.assertEqual(counter.get_total_flops(), 648)
        with torch.no_grad():
            torch.testing.assert_close(output, F.scaled_dot_product_attention(q, k, v))
        mask = torch.zeros(3, 5)
        counter, _ = self.count(lambda: torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
            q, k, v, 0.0, False, attn_mask=mask,
        ))
        self.assertEqual(counter.get_total_flops(), 678)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_attention_training_dropout_fails_explicitly(self):
        q = torch.randn(1, 2, 3, 4, device="cuda")
        with self.assertRaises(NotImplementedError):
            self.count(lambda: torch.ops.aten._scaled_dot_product_efficient_attention(q, q, q, None, False, 0.1))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_sdpa_preserves_existing_count_and_adds_only_missing_cost(self):
        q = torch.randn(1, 2, 3, 4, device="cuda")
        k, v = torch.randn(1, 2, 5, 4, device="cuda"), torch.randn(1, 2, 5, 4, device="cuda")
        with torch.no_grad(), FlopCounterMode(display=False) as baseline:
            expected_output = F.scaled_dot_product_attention(q, k, v)
        counter, output = self.count(lambda: F.scaled_dot_product_attention(q, k, v))
        self.assertEqual(counter.get_breakdown()["pytorch_flops"], baseline.get_total_flops())
        self.assertEqual(counter.get_total_flops(), 648)
        torch.testing.assert_close(output, expected_output, rtol=0, atol=0)

    def test_module_totals_reset_and_unhandled_operators(self):
        model = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4), nn.ReLU()).eval()
        counter, _ = self.count(lambda: model(torch.ones(1, 2, 4)))
        self.assertEqual(counter.get_total_flops(), 140)
        child_total = sum(sum(counts.values()) for name, counts in counter.get_flop_counts().items() if name.endswith(".0"))
        self.assertEqual(child_total, 72)

        x = torch.randn(2, 4)
        with torch.no_grad(), counter:
            F.relu(x)
        self.assertEqual(counter.get_total_flops(), 8)
        with torch.no_grad(), counter:
            torch.topk(x, 2)
        self.assertEqual(counter.get_total_flops(), 0)
        self.assertIn("aten.topk", counter.get_unhandled_ops())

    def test_small_production_fusion_decoder_and_beam_search(self):
        from src.semantic_cue_fusion.models import SemanticCueFusionCaptioner
        from src.shared.inference import beam_search
        from src.shared.vocabulary import Vocabulary

        vocab = Vocabulary(freq_threshold=1)
        vocab.build_vocabulary(["a woman riding a bicycle", "a white shirt"])
        model = SemanticCueFusionCaptioner(len(vocab), 8, 2, 1, 0.0, 6, vocab.pad_idx(), 10, 12, 1)
        model.eval().requires_grad_(False)
        visual, cues, mask = torch.randn(1, 5, 10), torch.randn(1, 2, 12), torch.ones(1, 2, dtype=torch.bool)
        ids = torch.tensor([[vocab.sos_idx(), 5, 6]])
        with torch.no_grad():
            memory = model.encode_memory(visual, cues, mask)
            expected = model.decoder(ids, memory)

        def forward():
            memory = model.encode_memory(visual, cues, mask)
            return model.decoder(ids, memory)

        counter, output = self.count(forward)
        torch.testing.assert_close(output, expected)
        self.assertGreater(counter.get_breakdown()["additional_flops"], 0)
        counter, sequences = self.count(lambda: beam_search(model.decoder, memory, vocab, beam_size=2, max_length=4))
        self.assertEqual(tuple(sequences.shape), (1, 4))
        self.assertGreater(counter.get_total_flops(), 0)


if __name__ == "__main__":
    unittest.main()

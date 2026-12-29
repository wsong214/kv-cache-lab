import os
import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from benchmark import forward
from kv_cache import CacheLayout, LabCache


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device(os.getenv("KV_TEST_DEVICE", "cpu"))
        self.layout = CacheLayout(layers=2, heads=2, head_dim=64, total_tokens=64, sinks=2)

    def test_storage_budget_and_quantized_values(self):
        compact = LabCache(self.layout, "compression", self.device)
        eviction = LabCache(self.layout, "eviction", self.device)
        full = LabCache(self.layout, "full", self.device)
        self.assertEqual(compact.storage_bytes, eviction.storage_bytes)
        self.assertEqual(compact.storage_bytes, self.layout.shared_budget_bytes)
        self.assertEqual(compact.data.dtype, torch.int8)
        self.assertEqual(compact.scales.dtype, torch.float16)
        self.assertEqual(full.storage_bytes, 64 * self.layout.fp16_bytes_per_token)
        v = torch.linspace(-1, 1, 64, device=self.device, dtype=torch.float16)
        v = v.expand(1, 2, 3, 64).clone()
        v[..., 0, :] = 0
        with torch.inference_mode():
            compact.prepare(3)
            keys, values = compact.update(v, -v, 0)
            compact.finish()
        torch.testing.assert_close(keys, v, atol=0.005, rtol=0)
        torch.testing.assert_close(values, -v, atol=0.005, rtol=0)
        self.assertEqual(compact.get_seq_length(), 3)

    def test_wrapped_chunk_and_decode_keep_exact_per_query_windows(self):
        layout = CacheLayout(1, 1, 64, 64, sinks=4)
        cache = LabCache(layout, "eviction", self.device)
        for count in [9, 9, 9, 9, 1, 9, 9, 9]:
            start = cache.seen
            positions, mask = cache.prepare(count)
            states = positions.to(torch.float16).reshape(1, 1, count, 1).expand(-1, -1, -1, 64)
            keys, _ = cache.update(states, states, 0)
            steps = keys[0, 0, :, 0]
            for index, query in enumerate(range(start, start + count)):
                visible = steps if mask is None else steps[mask[0, 0, index] == 0]
                expected = set(range(min(layout.sinks, query + 1)))
                expected.update(range(max(layout.sinks, query - cache.window + 1), query + 1))
                self.assertEqual(sorted(visible.tolist()), sorted(expected), query)
            cache.finish()

    @torch.inference_mode()
    def test_full_cache_matches_stock_qwen_attention(self):
        torch.manual_seed(7)
        config = Qwen2Config(
            vocab_size=80, hidden_size=256, intermediate_size=512,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            use_sliding_window=False, sliding_window=None, _attn_implementation="sdpa",
        )
        model = Qwen2ForCausalLM(config).to(self.device, torch.float16).eval()
        ids = torch.randint(config.vocab_size, (1, 24), device=self.device)
        stock = model.model(input_ids=ids, use_cache=False).last_hidden_state
        full = LabCache(self.layout, "full", self.device)
        split = [forward(model, full, chunk) for chunk in ids.split((7, 7, 9, 1), dim=1)]
        torch.testing.assert_close(torch.cat(split, dim=1), stock, rtol=0.003, atol=0.004)


if __name__ == "__main__":
    unittest.main()

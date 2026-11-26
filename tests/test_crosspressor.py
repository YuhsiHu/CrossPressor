"""CPU-only model/config checks; no forward, checkpoint changes, or timing."""

import unittest

from zpressor import CrossPressor
from zpressor.compression import KVCompressionConfig, KVCompressionPolicy, TokenLayout


class CrossPressorTest(unittest.TestCase):
    def test_budget_is_part_of_spatial_cache_identity(self):
        policy = KVCompressionPolicy(KVCompressionConfig(kv_beta=1.5))
        args = dict(support_count=1, height=5, width=5, stride=2, layer_idx=0)
        a = policy.support_spatial_indices(**args, budget=9)
        b = policy.support_spatial_indices(**args, budget=6)
        self.assertEqual(a.numel(), 9)
        self.assertEqual(b.numel(), 6)
        with self.assertRaises(RuntimeError):
            policy.support_spatial_indices(**args, budget=1)

    def test_budget_is_part_of_multilayer_cache_identity(self):
        policy = KVCompressionPolicy(KVCompressionConfig(kv_beta=1.5))
        args = dict(support_count=1, height=4, width=4, stride=2, layers=2,
                    routing_mode="view_layer_staggered")
        a = policy.multilayer_support_indices(**args, budget=4)
        self.assertEqual(tuple(a.shape), (2, 4))
        with self.assertRaises(RuntimeError):
            policy.multilayer_support_indices(**args, budget=1)

    def test_invalid_policy_values_are_rejected(self):
        for value in (float("nan"), float("inf"), -1.0, 0.0):
            with self.assertRaises(ValueError):
                KVCompressionConfig(kv_beta=value)
        for strides in ((1, 3), (1, 4, 2), (1, 2, 2), (1, 2.0)):
            with self.assertRaises(ValueError):
                KVCompressionConfig(stride_candidates=strides)

    def test_switch_has_no_checkpoint_keys(self):
        exact = CrossPressor(embed_dim=128, num_heads=1, num_layers=6)
        keys = tuple(exact.state_dict())
        exact.kv_compression_enabled = True
        self.assertEqual(keys, tuple(exact.state_dict()))
        other = CrossPressor(embed_dim=128, num_heads=1, num_layers=6)
        other.load_state_dict(exact.state_dict(), strict=True)
        self.assertEqual(other.kv_compression_enabled, False)

    def test_stride_budget_and_routing_cache(self):
        policy = KVCompressionPolicy(KVCompressionConfig(kv_beta=1.5))
        layout = TokenLayout(num_views=36, height=64, width=64)
        decision = policy.decide(layout)
        self.assertEqual(decision.kv_stride, 8)
        self.assertLessEqual(decision.kv_spatial_tokens, 1.5 * 64 * 64)
        kwargs = dict(support_count=35, height=64, width=64, stride=decision.kv_stride,
                      layers=6, routing_mode="view_layer_staggered", budget=decision.kv_budget)
        first = policy.multilayer_support_indices(**kwargs)
        second = policy.multilayer_support_indices(**kwargs)
        self.assertTrue(first.equal(second))


if __name__ == "__main__":
    unittest.main()

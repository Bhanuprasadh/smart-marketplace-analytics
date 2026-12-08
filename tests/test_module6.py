import unittest

from smsrtas.models import Product
from smsrtas.module6_production import (
    InvertedIndex,
    ShardedSearchEngine,
    SkipList,
    VersionAwareQueryCache,
    ab_experiment_design,
    decode_gaps,
    encode_gaps,
    intersect_with_skips,
    mrr,
    ndcg,
    reciprocal_rank_fusion,
    rerank_products,
    tokens,
    varbyte_decode,
    varbyte_encode,
)


class TestModule6Production(unittest.TestCase):
    def test_skip_list_and_gap_codecs(self):
        sl = SkipList(seed=7)
        for v in [10, 2, 35, 18, 7]:
            sl.insert(v)
        self.assertTrue(sl.contains(18))
        self.assertFalse(sl.contains(19))

        ids = [3, 10, 25, 150, 1024]
        self.assertEqual(decode_gaps(encode_gaps(ids)), ids)
        self.assertEqual(varbyte_decode(varbyte_encode(encode_gaps(ids))), encode_gaps(ids))

        inter, _ = intersect_with_skips([1, 3, 5, 8, 13, 21], [2, 3, 8, 12, 21, 34])
        self.assertEqual(inter, [3, 8, 21])

    def test_bm25_query_modes_and_rrf(self):
        docs = {
            1: "AeroDev 14 Lightweight laptop for programming, model LP-101",
            2: "Compact 5G Smartphone with OLED screen, model PH-102",
            3: "Ergonomic mesh chair with lumbar support, model CH-104",
        }
        idx = InvertedIndex(docs)
        self.assertEqual(idx.intersect_and(["lightweight", "programming"]), [1])
        self.assertEqual(idx.search("LP-101", k=3)[0][0], 1)
        self.assertIn("laptop", tokens("portable computer", mode="synonym"))

        fused = reciprocal_rank_fusion([[1, 2], [2, 3]], k=60)
        self.assertEqual(fused[0], 2)

    def test_rerank_and_version_aware_cache_invalidation(self):
        products: list[Product] = [
            {"id": 1, "title": "AeroDev 14", "description": "Lightweight laptop for programming", "category": "Electronics/Laptops", "price": 54990, "stock": 5, "version": 1},
            {"id": 2, "title": "Office Desk Chair", "description": "Mesh lumbar chair", "category": "Home/Furniture", "price": 18000, "stock": 3, "version": 1},
        ]
        reranked, latency_ms = rerank_products("lightweight laptop", products)
        self.assertEqual(reranked[0]["id"], 1)
        self.assertGreaterEqual(latency_ms, 0.0)

        cache = VersionAwareQueryCache(max_entries=4)
        k_v1 = cache.key("lightweight laptop", "Electronics/Laptops", 60000, catalogue_version=1)
        k_v2 = cache.key("lightweight laptop", "Electronics/Laptops", 60000, catalogue_version=2)
        cache.put(k_v1, [1])
        self.assertEqual(cache.get(k_v1), [1])
        # After catalogue update bumps version to 2, stale v1 result is never served
        self.assertIsNone(cache.get(k_v2))

    def test_sharded_global_bm25_parity_and_failover(self):
        docs = {
            i: f"Product {i} {'lightweight laptop programming' if i % 4 == 1 else 'smartphone accessory'}"
            for i in range(1, 41)
        }
        unsharded = InvertedIndex(docs).search("lightweight laptop", k=10)
        sharded = ShardedSearchEngine(docs, num_shards=4, replicas_per_shard=2)
        sharded.fail_replica(1, 0)
        res = sharded.search("lightweight laptop", k=10)
        self.assertEqual(res["results"], unsharded)
        self.assertIn((1, 1), res["used_replicas"])

        self.assertEqual(mrr([[2]], [[1, 2]]), 0.5)
        self.assertAlmostEqual(ndcg({1: 3, 2: 2}, [1, 2], k=2), 1.0)
        self.assertIn("guardrails", ab_experiment_design())


if __name__ == "__main__":
    unittest.main()

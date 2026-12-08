import random
import unittest

from smsrtas.models import Product
from smsrtas.module1_baseline import (
    DynamicBuffer,
    branch_heavy_filter,
    branch_light_filter,
    build_category_index,
    estimate_scan_costs,
    fingerprint,
    fingerprint_duplicates,
    generate_queries,
    indexed_search,
    indirect_access,
    linear_search,
    naive_duplicates,
    percentile,
    sequential_access,
)


def _sample_products() -> list[Product]:
    return [
        {"id": 1, "title": "Laptop 1", "description": "Lightweight", "category": "Electronics/Laptops", "price": 50000, "stock": 5, "version": 1},
        {"id": 2, "title": "Laptop 2", "description": "Heavy", "category": "Electronics/Laptops", "price": 75000, "stock": 3, "version": 1},
        {"id": 3, "title": "Laptop 3", "description": "Out of stock", "category": "Electronics/Laptops", "price": 40000, "stock": 0, "version": 1},
        {"id": 4, "title": "Phone 4", "description": "5G", "category": "Electronics/Phones", "price": 30000, "stock": 4, "version": 1},
    ]


class TestModule1Baseline(unittest.TestCase):
    def test_cost_model_estimates(self):
        c0 = estimate_scan_costs(0)
        self.assertEqual(c0.block_transfers, 0)
        c1 = estimate_scan_costs(100, block_size=16, leaf_chunk=8)
        self.assertEqual(c1.ram_operations, 100)
        self.assertEqual(c1.block_transfers, 7)
        self.assertGreater(c1.parallel_work, c1.parallel_span)

    def test_linear_and_indexed_search_agree(self):
        products = _sample_products()
        lin_res, lin_ops = linear_search(products, 60000, "Electronics/Laptops")
        index = build_category_index(products)
        idx_res, idx_ops = indexed_search(index, 60000, "Electronics/Laptops")
        self.assertEqual(lin_res, idx_res)
        self.assertEqual([p["id"] for p in lin_res], [1])
        self.assertEqual(lin_ops, 4)
        self.assertEqual(idx_ops, 3)

    def test_hardware_access_and_branch_equivalence(self):
        products = _sample_products()
        indices = [3, 1, 0, 2]
        self.assertEqual(sequential_access(products), indirect_access(products, indices))
        prices = [p["price"] for p in products]
        stocks = [p["stock"] for p in products]
        self.assertEqual(
            branch_heavy_filter(prices, stocks, 60000),
            branch_light_filter(prices, stocks, 60000),
        )

    def test_dynamic_buffer_amortised_accounting(self):
        buf = DynamicBuffer()
        traces = [buf.trace_append(i) for i in range(16)]
        self.assertEqual(buf.capacity, 16)
        self.assertEqual(buf.total_copies, 1 + 2 + 4 + 8)
        self.assertTrue(all(t["amortised_cost"] <= 3 for t in traces))

    def test_fingerprints_and_forced_collisions(self):
        texts = [f"item-{i}" for i in range(40)] + ["item-0", "item-5"]
        expected, _ = naive_duplicates(texts)
        dups, _, collisions = fingerprint_duplicates(texts, bits=4)
        self.assertEqual(dups, expected)
        self.assertGreater(collisions, 0)
        self.assertNotEqual(fingerprint("alpha", 32), fingerprint("beta", 32))
        with self.assertRaises(ValueError):
            fingerprint("alpha", 0)

    def test_batch_helpers(self):
        products = _sample_products()
        queries = generate_queries(products, count=10, seed=7)
        self.assertEqual(len(queries), 10)
        self.assertEqual(percentile([], 95), 0.0)
        self.assertAlmostEqual(percentile([10.0, 20.0, 30.0, 40.0], 50), 25.0)


if __name__ == "__main__":
    unittest.main()

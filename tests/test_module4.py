import unittest

from smsrtas.models import Product
from smsrtas.module4_vector import (
    BallTree,
    HNSWIndex,
    IVFIndex,
    KDTree,
    PStableLSH,
    ProductQuantizer,
    RandomProjectionLSH,
    ResidualQuantizer,
    cosine_similarity,
    distance_concentration_stats,
    dot_product,
    euclidean_distance,
    exhaustive_vector_search,
    filtered_vector_search,
    fixed_vector,
    hamming_vector_distance,
    manhattan_distance,
    nsg_navigation_trace,
    opq_rotation_matrix,
    rotate_vector,
    supplied_diskann_traces,
)


class TestModule4Vector(unittest.TestCase):
    def test_semantic_fixed_vector_paraphrase(self):
        docs = {
            1: "AeroDev 14 Lightweight laptop for programming with 16GB RAM",
            2: "Compact 5G Smartphone with OLED display",
            3: "Ergonomic mesh office chair with lumbar support",
        }
        ranked = exhaustive_vector_search("portable computer", docs, k=3, dimension=32)
        self.assertEqual(ranked[0][0], 1)
        stats = distance_concentration_stats({k: fixed_vector(v) for k, v in docs.items()}, fixed_vector("portable computer"))
        self.assertGreaterEqual(stats["max_dist"], stats["min_dist"])

    def test_five_metrics_and_lsh_families(self):
        v1 = [1.0, 0.0, 0.0, 0.0]
        v2 = [0.0, 1.0, 0.0, 0.0]
        self.assertAlmostEqual(euclidean_distance(v1, v2), 2 ** 0.5)
        self.assertEqual(manhattan_distance(v1, v2), 2.0)
        self.assertEqual(dot_product(v1, v2), 0.0)
        self.assertEqual(cosine_similarity(v1, v1), 1.0)
        self.assertEqual(hamming_vector_distance([1, 0, 1, 1], [1, 1, 0, 1]), 2)

        rp = RandomProjectionLSH(dimension=4, tables=8, bands=2)
        ps = PStableLSH(dimension=4, tables=8, hashes_per_table=2, bucket_width=1.0)
        rp.add(1, v1)
        ps.add(1, v1)
        self.assertIn(1, rp.candidates([0.99, 0.01, 0.0, 0.0]))
        self.assertIn(1, ps.candidates([0.99, 0.01, 0.0, 0.0]))

    def test_kd_ball_hnsw_nsg_and_diskann(self):
        pts = {
            1: [0.0, 0.0, 0.0, 0.0],
            2: [0.1, 0.2, 0.0, 0.0],
            3: [5.0, 5.0, 5.0, 5.0],
            4: [8.0, 8.0, 8.0, 8.0],
        }
        kd = KDTree(pts)
        ball = BallTree(pts, leaf_size=2)
        q = [0.05, 0.1, 0.0, 0.0]
        self.assertEqual([x[0] for x in kd.nearest(q, k=2)], [1, 2])
        self.assertEqual([x[0] for x in ball.nearest(q, k=2)], [1, 2])
        self.assertGreater(kd.last_nodes_visited, 0)
        self.assertGreater(ball.last_nodes_visited, 0)

        hnsw = HNSWIndex(pts, m=4, ef_construction=8)
        self.assertIn(1, hnsw.search(q, k=2, ef_search=8))
        trace = nsg_navigation_trace(pts, q, k=2)
        self.assertEqual(trace["top_k"], [1, 2])
        self.assertEqual(len(supplied_diskann_traces()), 3)

    def test_ivf_pq_opq_and_residual_quantizer(self):
        vecs = {i: fixed_vector(f"item {i} laptop", 16) for i in range(1, 25)}
        ivf = IVFIndex(vecs, clusters=4)
        cands = ivf.search(vecs[1], probes=2)
        self.assertIn(1, cands)

        train = list(vecs.values())
        pq = ProductQuantizer(subvectors=4, codebooks=4)
        pq.fit(train)
        rq = ResidualQuantizer(subvectors=4, codebooks=4)
        rq.fit(train)
        self.assertLessEqual(rq.reconstruction_error(train[0]), pq.reconstruction_error(train[0]) + 1e-6)

        rot = opq_rotation_matrix(16)
        rotated = rotate_vector(rot, train[0])
        self.assertAlmostEqual(sum(x * x for x in rotated), 1.0, places=5)

    def test_prefilter_vs_postfilter(self):
        products: list[Product] = [
            {"id": i, "title": f"Laptop {i}", "description": "Lightweight laptop for programming", "category": "Electronics/Laptops", "price": 90000 if i <= 15 else 45000, "stock": 5, "version": 1}
            for i in range(1, 21)
        ]
        pre = filtered_vector_search("lightweight laptop", products, category="Electronics/Laptops", max_price=50000, k=5, strategy="prefilter")
        post = filtered_vector_search("lightweight laptop", products, category="Electronics/Laptops", max_price=50000, k=5, strategy="postfilter", ann_pool=10)
        self.assertEqual(len(pre), 5)
        self.assertLess(len(post), len(pre))


if __name__ == "__main__":
    unittest.main()

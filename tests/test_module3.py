import unittest

from smsrtas.module3_probabilistic import (
    BloomFilter,
    CountMinSketch,
    CountingBloomFilter,
    CuckooFilter,
    HyperLogLog,
    MinHash,
    MinHashLSH,
    MisraGries,
    ScalableBloomFilter,
    SpaceSaving,
    TDigest,
    hamming_distance,
    jaccard,
    shingles,
    simhash,
)


class TestModule3Probabilistic(unittest.TestCase):
    def test_bloom_scalable_counting_and_cuckoo(self):
        bf = BloomFilter(capacity=200, false_positive_rate=0.01)
        for i in range(100):
            bf.add(f"prod-{i}")
        for i in range(100):
            self.assertTrue(bf.contains(f"prod-{i}"))

        sbf = ScalableBloomFilter(initial_capacity=20, false_positive_rate=0.02)
        for i in range(80):
            sbf.add(f"s-{i}")
        self.assertGreater(len(sbf.filters), 1)
        for i in range(80):
            self.assertTrue(sbf.contains(f"s-{i}"))

        cbf = CountingBloomFilter(capacity=100)
        cbf.add("sku-1")
        cbf.add("sku-1")
        self.assertTrue(cbf.remove("sku-1"))
        self.assertTrue(cbf.contains("sku-1"))
        self.assertTrue(cbf.remove("sku-1"))
        self.assertFalse(cbf.contains("sku-1"))

        cuckoo = CuckooFilter(buckets=64, slots=4)
        for i in range(40):
            self.assertTrue(cuckoo.insert(f"ck-{i}"))
        self.assertTrue(cuckoo.contains("ck-5"))
        self.assertTrue(cuckoo.remove("ck-5"))
        self.assertFalse(cuckoo.contains("ck-5"))

    def test_hll_cms_and_tdigest(self):
        h1 = HyperLogLog(precision=10, seed=1)
        h2 = HyperLogLog(precision=10, seed=1)
        for i in range(300):
            h1.add(f"u-{i}")
        for i in range(150, 450):
            h2.add(f"u-{i}")
        merged = h1.merge(h2)
        self.assertLess(abs(merged.count() - 450) / 450, 0.15)

        cms = CountMinSketch.from_error_bounds(epsilon=0.02, delta=0.01)
        cms.add("laptop", 50)
        cms.add("phone", 10)
        self.assertGreaterEqual(cms.estimate("laptop"), 50)
        self.assertGreaterEqual(cms.estimate("phone"), 10)

        td = TDigest(compression=100)
        for x in range(1, 1001):
            td.add(float(x))
        self.assertAlmostEqual(td.quantile(0.50), 500.0, delta=30.0)
        self.assertAlmostEqual(td.quantile(0.95), 950.0, delta=25.0)
        self.assertAlmostEqual(td.quantile(0.99), 990.0, delta=20.0)

    def test_duplicates_minhash_lsh_simhash_and_heavy_hitters(self):
        a = "Lightweight laptop for programming with 16GB RAM and NVMe SSD"
        b = "Lightweight laptop for programming with 16GB RAM, NVMe SSD"
        c = "Ergonomic mesh office chair with lumbar support"
        sa, sb, sc = shingles(a, 3), shingles(b, 3), shingles(c, 3)
        self.assertGreater(jaccard(sa, sb), jaccard(sa, sc))

        mh = MinHash(permutations=64, seed=42)
        sig_a, sig_b, sig_c = mh.signature(sa), mh.signature(sb), mh.signature(sc)
        lsh = MinHashLSH(bands=16, rows_per_band=4)
        lsh.add(1, sig_a)
        lsh.add(2, sig_b)
        lsh.add(3, sig_c)
        self.assertIn((1, 2), lsh.candidate_pairs())
        self.assertLess(hamming_distance(simhash(a), simhash(b)), hamming_distance(simhash(a), simhash(c)))

        stream = ["laptop"] * 12 + ["phone"] * 8 + ["chair"] * 2 + ["mouse"]
        mg = MisraGries(capacity=2)
        ss = SpaceSaving(capacity=2)
        for item in stream:
            mg.add(item)
            ss.add(item)
        self.assertIn("laptop", {k for k, _ in mg.ranked()})
        self.assertEqual(ss.ranked()[0][0], "laptop")


if __name__ == "__main__":
    unittest.main()

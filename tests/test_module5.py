import unittest

from smsrtas.models import Event
from smsrtas.module3_probabilistic import CountMinSketch, HyperLogLog
from smsrtas.module5_streaming import (
    FlajoletMartin,
    LRUCache,
    ReservoirSampler,
    StreamingPipeline,
    WindowAnalytics,
    WindowedHLL,
    bounded_state_report,
    cms_join_size_estimate,
    demand_shift,
    evaluate_drift_detector,
    hll_union_and_jaccard_overlap,
    offline_optimal_paging,
)


class TestModule5Streaming(unittest.TestCase):
    def test_bounded_state_and_window_boundary(self):
        events = [
            Event(100, "search", "u1", 1, "laptop", "Electronics/Laptops"),
            Event(400, "view", "u2", 2, "", "Electronics/Phones"),
            Event(450, "purchase", "u1", 2, "", "Electronics/Phones"),
            Event(50, "search", "u3", 3, "late", "Home/Furniture"),
        ]
        win = WindowAnalytics(window_seconds=300, late_policy="drop")
        for ev in events:
            win.add(ev)
        self.assertEqual(win.late_events, 1)
        self.assertEqual(win.unique_users(), 2)

        report = bounded_state_report(events)
        self.assertEqual(report["events_processed"], 4)
        self.assertGreater(report["analytics_state_bytes"], 0)

    def test_reservoir_fm_and_windowed_hll(self):
        sampler = ReservoirSampler(capacity=10, seed=7)
        fm = FlajoletMartin()
        whll = WindowedHLL(bucket_seconds=60, window_buckets=3, precision=10)
        for i in range(1, 201):
            sampler.add(i)
            fm.add(f"user-{i}")
            whll.add(i * 2, f"user-{i}")
        self.assertEqual(len(sampler.values), 10)
        self.assertGreater(fm.count(), 100)
        self.assertGreater(whll.count(), 50)

    def test_cms_join_and_hll_union_overlap(self):
        c1 = CountMinSketch(width=128, depth=4)
        c2 = CountMinSketch(width=128, depth=4)
        for _ in range(10):
            c1.add("laptop")
            c2.add("laptop")
        for _ in range(5):
            c1.add("phone")
        self.assertGreaterEqual(cms_join_size_estimate(c1, c2), 100)

        h1, h2 = HyperLogLog(10), HyperLogLog(10)
        for i in range(100):
            h1.add(f"u-{i}")
        for i in range(50, 150):
            h2.add(f"u-{i}")
        overlap = hll_union_and_jaccard_overlap(h1, h2, jaccard_est=50 / 150)
        self.assertGreater(overlap["union_estimate"], 120)
        self.assertGreater(overlap["intersection_estimate"], 30)

    def test_lru_belady_and_drift(self):
        seq = ["a", "b", "c", "b", "a", "d", "a", "b"]
        lru = LRUCache(capacity=2)
        faults = 0
        for p in seq:
            if lru.get(p) is None:
                faults += 1
                lru.put(p, p)
        opt = offline_optimal_paging(seq, capacity=2)
        self.assertGreaterEqual(faults, opt)

        self.assertTrue(demand_shift(["laptop"] * 20, ["phone"] * 20, threshold=0.5))
        cats = ["Electronics/Laptops"] * 60 + ["Electronics/Phones"] * 60
        drift = evaluate_drift_detector(cats, shift_index=60, window_size=20, threshold=0.4)
        self.assertTrue(drift["detected"])
        self.assertEqual(drift["false_alarms"], 0)

    def test_streaming_pipeline_dedup_and_late(self):
        events = [
            Event(1, "search", "u1", 1, "laptop", "Electronics/Laptops"),
            Event(1, "search", "u1", 1, "laptop", "Electronics/Laptops"),
            Event(-2, "view", "u2", 2, "", "Electronics/Phones"),
            Event(10, "view", "u2", 2, "", "Electronics/Phones"),
        ]
        summary = StreamingPipeline().process(events)
        self.assertEqual(summary["duplicates_removed"], 1)
        self.assertEqual(summary["late_events"], 1)
        self.assertEqual(summary["exact_totals"], {"search": 1, "view": 1})


if __name__ == "__main__":
    unittest.main()

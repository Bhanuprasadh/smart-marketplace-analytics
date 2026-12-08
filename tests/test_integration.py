import unittest
from pathlib import Path

from smsrtas.models import load_events, load_judged_queries, load_products
from smsrtas.module2_exact import PersistentSegmentTree
from smsrtas.module4_vector import exhaustive_vector_search
from smsrtas.module5_streaming import StreamingPipeline
from smsrtas.module6_production import InvertedIndex, mrr, ndcg, reciprocal_rank_fusion

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


class TestEndToEndIntegration(unittest.TestCase):
    def test_catalogue_datasets_loaded(self):
        p20 = load_products(DATA_DIR / "products_20.csv")
        p1000 = load_products(DATA_DIR / "products_1000.csv")
        self.assertEqual(len(p20), 20)
        self.assertEqual(len(p1000), 1000)

    def test_persistent_version_stock_update(self):
        products = load_products(DATA_DIR / "products_1000.csv")
        stocks = [p["stock"] for p in products]
        pst = PersistentSegmentTree(stocks)
        v1 = pst.update(0, 0, -stocks[0])
        self.assertEqual(pst.range_sum(0, 0, 0), stocks[0])
        self.assertEqual(pst.range_sum(v1, 0, 0), 0)

    def test_streaming_replay_handles_duplicates_and_drift(self):
        events = load_events(DATA_DIR / "events.csv")
        summary = StreamingPipeline().process(events)
        self.assertGreater(summary["duplicates_removed"], 0)
        self.assertGreater(summary["late_events"], 0)
        self.assertTrue(summary["drift"]["detected"])

    def test_held_out_hybrid_beats_single_modalities(self):
        products = load_products(DATA_DIR / "products_1000.csv")
        judgments = load_judged_queries(DATA_DIR / "judged_queries.csv")
        documents = {p["id"]: f"{p['title']} {p['description']}" for p in products}
        lexical_idx = InvertedIndex(documents)

        dense_mrrs = []
        hybrid_mrrs = []
        for j in judgments:
            lex = [doc_id for doc_id, _ in lexical_idx.search(j.query, k=30)]
            den = [doc_id for doc_id, _ in exhaustive_vector_search(j.query, documents, k=30)]
            hyb = reciprocal_rank_fusion([lex, den], k=60)[:20]
            dense_mrrs.append(mrr([j.relevant_ids], [den]))
            hybrid_mrrs.append(mrr([j.relevant_ids], [hyb]))
            self.assertGreater(ndcg(j.graded_relevance, hyb, k=10), 0.0)

        self.assertGreater(sum(dense_mrrs) / len(dense_mrrs), 0.3)
        self.assertGreater(sum(hybrid_mrrs) / len(hybrid_mrrs), 0.7)

    def test_all_session_artifacts_and_milestones_exist(self):
        sessions_dir = ROOT / "artifacts" / "sessions"
        milestones_dir = ROOT / "artifacts" / "milestones"
        for i in range(1, 37):
            path = sessions_dir / f"L{i:02d}_T{i:02d}.md"
            self.assertTrue(path.exists(), f"Missing {path.name}")
            content = path.read_text(encoding="utf-8")
            self.assertIn("## 1. Input Fixture", content)
            self.assertIn("## 3. Expected vs Observed Result", content)
            self.assertIn("## 4. Individual Explanation", content)
        for m in range(1, 7):
            path = milestones_dir / f"M{m}_report.md"
            self.assertTrue(path.exists(), f"Missing {path.name}")

    def test_benchmark_and_evaluation_csvs_exist(self):
        results_dir = ROOT / "results"
        expected = [
            "hardware_benchmark.csv",
            "amortized.csv",
            "fingerprints.csv",
            "optimization.csv",
            "batch_benchmark.csv",
            "range_benchmark.csv",
            "persistence_benchmark.csv",
            "suffix_benchmark.csv",
            "automaton_benchmark.csv",
            "advanced_benchmark.csv",
            "vector_benchmark.csv",
            "streaming_benchmark.csv",
            "final_evaluation.csv",
            "final_acceptance.csv",
            "milestone_reports.csv",
            "session_evidence.csv",
        ]
        for filename in expected:
            self.assertTrue((results_dir / filename).exists(), f"Missing {filename}")


if __name__ == "__main__":
    unittest.main()

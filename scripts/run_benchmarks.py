"""Unified reproducible benchmark suite covering Modules 1 through 6."""

from __future__ import annotations

import csv
import gc
import math
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smsrtas.models import Product, load_events, load_judged_queries, load_products
from smsrtas.module1_baseline import (
    DynamicBuffer,
    build_category_index,
    fingerprint_duplicates,
    generate_queries,
    indexed_search,
    indirect_access,
    linear_search,
    naive_duplicates,
    percentile,
    sequential_access,
)
from smsrtas.module2_exact import (
    FenwickTree,
    LazySegmentTree,
    PersistentSegmentTree,
    SuffixArrayIndex,
    SuffixAutomatonIndex,
    naive_substring_search,
)
from smsrtas.module3_probabilistic import (
    BloomFilter,
    CountMinSketch,
    HyperLogLog,
    TDigest,
)
from smsrtas.module4_vector import (
    BallTree,
    HNSWIndex,
    IVFIndex,
    KDTree,
    ProductQuantizer,
    exhaustive_vector_search,
    fixed_vector,
)
from smsrtas.module5_streaming import StreamingPipeline, bounded_state_report
from smsrtas.module6_production import (
    InvertedIndex,
    mrr,
    ndcg,
    reciprocal_rank_fusion,
    rerank_products,
)

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _synth_products(size: int, seed: int = 42) -> list[Product]:
    rng = random.Random(seed)
    cats = ["Electronics/Laptops", "Electronics/Phones", "Electronics/Accessories", "Home/Furniture"]
    return [
        {
            "id": i,
            "title": f"Product {i}",
            "description": f"Marketplace description {i}",
            "category": rng.choice(cats),
            "price": rng.randint(10000, 100000),
            "stock": rng.randint(0, 20),
            "version": 1,
        }
        for i in range(1, size + 1)
    ]


def run_module1_benchmarks() -> None:
    # 1. Hardware sequential vs indirect access
    hw_rows = []
    for size in (20, 1000, 10000, 50000):
        rng = random.Random(42)
        prods = _synth_products(size)
        indices = list(range(size))
        rng.shuffle(indices)
        assert sequential_access(prods) == indirect_access(prods, indices)
        seq_t, ind_t = [], []
        for _ in range(10):
            t0 = time.perf_counter_ns()
            sequential_access(prods)
            seq_t.append((time.perf_counter_ns() - t0) / 1_000_000)
            t0 = time.perf_counter_ns()
            indirect_access(prods, indices)
            ind_t.append((time.perf_counter_ns() - t0) / 1_000_000)
        sm, im = statistics.median(seq_t), statistics.median(ind_t)
        hw_rows.append({
            "size": size,
            "sequential_ms": round(sm, 4),
            "indirect_ms": round(im, 4),
            "ratio": round(im / sm, 2) if sm else 0.0,
        })
    _write_csv(RESULTS_DIR / "hardware_benchmark.csv", hw_rows)

    # 2. Amortised dynamic buffer
    buf = DynamicBuffer()
    amort_rows = []
    for i in range(32):
        tr = buf.trace_append(f"event_{i}")
        tr["append"] = i + 1
        amort_rows.append(tr)
    _write_csv(RESULTS_DIR / "amortized.csv", amort_rows)

    # 3. Fingerprints
    fp_rows = []
    rng = random.Random(42)
    for size in (20, 500, 2000):
        uniq = max(1, int(size * 0.8))
        descs = [f"Marketplace product description {i}" for i in range(uniq)]
        descs += rng.choices(descs, k=size - uniq)
        rng.shuffle(descs)
        t0 = time.perf_counter_ns()
        expected, naive_cmp = naive_duplicates(descs)
        naive_ms = (time.perf_counter_ns() - t0) / 1_000_000
        for bits in (4, 8, 16, 32, 64):
            t0 = time.perf_counter_ns()
            dups, hash_cmp, cols = fingerprint_duplicates(descs, bits)
            hash_ms = (time.perf_counter_ns() - t0) / 1_000_000
            assert dups == expected
            fp_rows.append({
                "size": size,
                "bits": bits,
                "duplicates": dups,
                "collisions": cols,
                "naive_comparisons": naive_cmp,
                "hash_comparisons": hash_cmp,
                "naive_ms": round(naive_ms, 4),
                "hash_ms": round(hash_ms, 4),
                "speedup": round(naive_ms / hash_ms, 2) if hash_ms else 0.0,
            })
    _write_csv(RESULTS_DIR / "fingerprints.csv", fp_rows)

    # 4. Profiling-driven optimisation & Batch performance
    opt_rows = []
    batch_rows = []
    for size in (20, 1000, 10000, 50000):
        prods = _synth_products(size)
        t0 = time.perf_counter_ns()
        index = build_category_index(prods)
        build_ms = (time.perf_counter_ns() - t0) / 1_000_000

        base_res, base_ops = linear_search(prods, 60000, "Electronics/Laptops")
        idx_res, idx_ops = indexed_search(index, 60000, "Electronics/Laptops")
        assert base_res == idx_res

        bt, ot = [], []
        for _ in range(15):
            t0 = time.perf_counter_ns()
            linear_search(prods, 60000, "Electronics/Laptops")
            bt.append((time.perf_counter_ns() - t0) / 1_000_000)
            t0 = time.perf_counter_ns()
            indexed_search(index, 60000, "Electronics/Laptops")
            ot.append((time.perf_counter_ns() - t0) / 1_000_000)
        bm, om = statistics.median(bt), statistics.median(ot)
        savings = bm - om
        opt_rows.append({
            "size": size,
            "matches": len(base_res),
            "baseline_operations": base_ops,
            "optimized_operations": idx_ops,
            "baseline_ms": round(bm, 6),
            "optimized_ms": round(om, 6),
            "index_build_ms": round(build_ms, 6),
            "speedup": round(bm / om, 2) if om else 0.0,
            "operation_reduction": round((1 - idx_ops / base_ops) * 100, 2),
            "break_even_queries": int(build_ms / savings) + 1 if savings > 0 else -1,
        })

        for batch_size in (10, 100):
            queries = generate_queries(prods, count=batch_size, seed=42)
            b_lat, o_lat = [], []
            b_ops_tot, o_ops_tot = 0, 0
            t_b0 = time.perf_counter_ns()
            for cat, mp in queries:
                t0 = time.perf_counter_ns()
                _, ops = linear_search(prods, mp, cat)
                b_lat.append((time.perf_counter_ns() - t0) / 1_000_000)
                b_ops_tot += ops
            b_batch_ms = (time.perf_counter_ns() - t_b0) / 1_000_000

            t_o0 = time.perf_counter_ns()
            for cat, mp in queries:
                t0 = time.perf_counter_ns()
                _, ops = indexed_search(index, mp, cat)
                o_lat.append((time.perf_counter_ns() - t0) / 1_000_000)
                o_ops_tot += ops
            o_batch_ms = (time.perf_counter_ns() - t_o0) / 1_000_000

            batch_rows.append({
                "size": size,
                "batch_size": batch_size,
                "baseline_p50_ms": round(statistics.median(b_lat), 6),
                "baseline_p95_ms": round(percentile(b_lat, 95), 6),
                "optimized_p50_ms": round(statistics.median(o_lat), 6),
                "optimized_p95_ms": round(percentile(o_lat, 95), 6),
                "baseline_batch_ms": round(b_batch_ms, 6),
                "optimized_batch_ms": round(o_batch_ms, 6),
                "index_build_ms": round(build_ms, 6),
                "baseline_qps": round(batch_size * 1000 / b_batch_ms, 2) if b_batch_ms else 0.0,
                "optimized_qps": round(batch_size * 1000 / o_batch_ms, 2) if o_batch_ms else 0.0,
                "baseline_operations": b_ops_tot,
                "optimized_operations": o_ops_tot,
                "speedup": round(b_batch_ms / o_batch_ms, 2) if o_batch_ms else 0.0,
                "end_to_end_speedup": round(b_batch_ms / (o_batch_ms + build_ms), 2) if (o_batch_ms + build_ms) else 0.0,
                "correctness": True,
            })
    _write_csv(RESULTS_DIR / "optimization.csv", opt_rows)
    _write_csv(RESULTS_DIR / "batch_benchmark.csv", batch_rows)


def run_module2_benchmarks() -> None:
    # 1. Fenwick & Lazy Segment Tree
    range_rows = []
    for size in (100, 1000, 10000):
        rng = random.Random(42)
        vals = [rng.randint(0, 100) for _ in range(size)]
        for algo_name, is_range in (("Fenwick Tree", False), ("Lazy Segment Tree", True)):
            ops = []
            for _ in range(400):
                l = rng.randrange(size)
                r = rng.randrange(l, size)
                if rng.random() < 0.5:
                    ops.append(("u", l, l if not is_range else r, 3))
                else:
                    ops.append(("q", l, r, 0))
            arr = vals[:]
            t0 = time.perf_counter_ns()
            expected = []
            for kind, l, r, d in ops:
                if kind == "u":
                    for k in range(l, r + 1):
                        arr[k] += d
                else:
                    expected.append(sum(arr[l:r + 1]))
            b_ms = (time.perf_counter_ns() - t0) / 1_000_000

            t0 = time.perf_counter_ns()
            tree = FenwickTree(vals) if not is_range else LazySegmentTree(vals)
            build_ms = (time.perf_counter_ns() - t0) / 1_000_000
            t0 = time.perf_counter_ns()
            actual = []
            for kind, l, r, d in ops:
                if kind == "u":
                    if is_range:
                        tree.range_add(l, r, d)  # type: ignore[union-attr]
                    else:
                        tree.update(l, d)  # type: ignore[union-attr]
                else:
                    actual.append(tree.range_sum(l, r))
            o_ms = (time.perf_counter_ns() - t0) / 1_000_000
            assert actual == expected
            range_rows.append({
                "algorithm": algo_name,
                "size": size,
                "operations": len(ops),
                "baseline_ms": round(b_ms, 6),
                "optimized_ms": round(o_ms, 6),
                "build_ms": round(build_ms, 6),
                "speedup": round(b_ms / o_ms, 2) if o_ms else 0.0,
                "end_to_end_speedup": round(b_ms / (o_ms + build_ms), 2) if (o_ms + build_ms) else 0.0,
                "correctness": True,
            })
    _write_csv(RESULTS_DIR / "range_benchmark.csv", range_rows)

    # 2. Persistent Segment Tree vs Full Copy
    pers_rows = []
    for size in (100, 1000):
        for updates_n in (100, 500):
            rng = random.Random(42)
            vals = [rng.randint(0, 100) for _ in range(size)]
            updates = [(rng.randrange(i + 1), rng.randrange(size), rng.randint(-5, 5)) for i in range(updates_n)]
            queries = []
            for _ in range(200):
                l = rng.randrange(size)
                r = rng.randrange(l, size)
                queries.append((rng.randrange(updates_n + 1), l, r))

            def run_full():
                snaps = [vals[:]]
                for par, idx, d in updates:
                    s = snaps[par][:]
                    s[idx] += d
                    snaps.append(s)
                return [sum(snaps[v][l:r + 1]) for v, l, r in queries]

            def run_pst():
                pst = PersistentSegmentTree(vals)
                for par, idx, d in updates:
                    pst.update(par, idx, d)
                return [pst.range_sum(v, l, r) for v, l, r in queries], pst.node_count

            t0 = time.perf_counter_ns()
            b_res = run_full()
            b_ms = (time.perf_counter_ns() - t0) / 1_000_000
            t0 = time.perf_counter_ns()
            o_res, node_cnt = run_pst()
            o_ms = (time.perf_counter_ns() - t0) / 1_000_000
            assert b_res == o_res

            gc.collect()
            tracemalloc.start()
            _ = run_full()
            b_cur, b_pk = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            gc.collect()
            tracemalloc.start()
            _ = run_pst()
            o_cur, o_pk = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            pers_rows.append({
                "size": size,
                "updates": updates_n,
                "versions": updates_n + 1,
                "queries": len(queries),
                "baseline_ms": round(b_ms, 6),
                "optimized_ms": round(o_ms, 6),
                "baseline_memory_kib": round(b_cur / 1024, 3),
                "optimized_memory_kib": round(o_cur / 1024, 3),
                "baseline_peak_kib": round(b_pk / 1024, 3),
                "optimized_peak_kib": round(o_pk / 1024, 3),
                "snapshot_slots": size * (updates_n + 1),
                "persistent_nodes": node_cnt,
                "speedup": round(b_ms / o_ms, 2) if o_ms else 0.0,
                "memory_reduction_pct": round((1 - o_cur / b_cur) * 100, 2) if b_cur else 0.0,
                "correctness": True,
            })
    _write_csv(RESULTS_DIR / "persistence_benchmark.csv", pers_rows)

    # 3. Suffix Array & Automaton
    products_1000 = load_products(DATA_DIR / "products_1000.csv")
    sa_rows, sam_rows = [], []
    for size in (20, 200, 1000):
        docs = {p["id"]: p["description"] for p in products_1000[:size]}
        t0 = time.perf_counter_ns()
        sa_idx = SuffixArrayIndex(docs)
        sa_build = (time.perf_counter_ns() - t0) / 1_000_000
        t0 = time.perf_counter_ns()
        sam_idx = SuffixAutomatonIndex(docs)
        sam_build = (time.perf_counter_ns() - t0) / 1_000_000

        queries = ["laptop", "programming", "smartphone", "lumbar", "absent_term"]
        t0 = time.perf_counter_ns()
        for q in queries:
            assert sa_idx.search(q) == naive_substring_search(docs, q)
        sa_q_ms = (time.perf_counter_ns() - t0) / 1_000_000
        t0 = time.perf_counter_ns()
        for q in queries:
            assert sam_idx.search(q) == naive_substring_search(docs, q)
        sam_q_ms = (time.perf_counter_ns() - t0) / 1_000_000
        t0 = time.perf_counter_ns()
        for q in queries:
            naive_substring_search(docs, q)
        naive_q_ms = (time.perf_counter_ns() - t0) / 1_000_000

        sa_rows.append({
            "size": size,
            "build_ms": round(sa_build, 4),
            "suffix_query_ms": round(sa_q_ms, 4),
            "naive_query_ms": round(naive_q_ms, 4),
            "speedup": round(naive_q_ms / sa_q_ms, 2) if sa_q_ms else 0.0,
            "text_length": len(sa_idx.text),
        })
        sam_rows.append({
            "size": size,
            "build_ms": round(sam_build, 4),
            "automaton_query_ms": round(sam_q_ms, 4),
            "naive_query_ms": round(naive_q_ms, 4),
            "states": sam_idx.state_count,
            "transitions": sam_idx.transition_count,
            "clones": sam_idx.clone_count,
        })
    _write_csv(RESULTS_DIR / "suffix_benchmark.csv", sa_rows)
    _write_csv(RESULTS_DIR / "automaton_benchmark.csv", sam_rows)


def run_module3_benchmarks() -> None:
    rows = []
    for size in (100, 1000, 10000):
        bloom = BloomFilter(capacity=size, false_positive_rate=0.01)
        hll = HyperLogLog(10)
        cms = CountMinSketch.from_error_bounds(epsilon=0.01, delta=0.01)
        digest = TDigest(compression=100)
        t0 = time.perf_counter_ns()
        for idx in range(size):
            bloom.add(f"item-{idx}")
            hll.add(f"user-{idx % max(1, size // 2)}")
            cms.add("lightweight laptop", 1)
            digest.add(float(idx))
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000
        fp = sum(bloom.contains(f"absent-{idx}") for idx in range(200))
        exact_u = max(1, size // 2)
        rows.append({
            "size": size,
            "elapsed_ms": round(elapsed_ms, 4),
            "bloom_fp_rate": round(fp / 200.0, 4),
            "hll_estimate": hll.count(),
            "hll_rel_error": round(abs(hll.count() - exact_u) / exact_u, 4),
            "cms_estimate": cms.estimate("lightweight laptop"),
            "tdigest_p95": round(digest.quantile(0.95), 2),
        })
    _write_csv(RESULTS_DIR / "advanced_benchmark.csv", rows)


def run_module4_benchmarks() -> None:
    products = load_products(DATA_DIR / "products_1000.csv")
    subset = products[:200]
    rows = []
    for dim in (8, 16, 32):
        vecs = {p["id"]: fixed_vector(f"{p['title']} {p['description']}", dim) for p in subset}
        q_vec = fixed_vector("portable computer for coding", dim)
        exact_sorted = sorted(
            ((doc_id, sum((a - b) ** 2 for a, b in zip(q_vec, v))) for doc_id, v in vecs.items()),
            key=lambda item: (item[1], item[0]),
        )
        exact_top10 = [doc_id for doc_id, _ in exact_sorted[:10]]
        kth_dist = exact_sorted[9][1]
        exact_tied_set = {doc_id for doc_id, d in exact_sorted if d <= kth_dist + 1e-9}

        kd = KDTree(vecs)
        t0 = time.perf_counter_ns()
        kd_res = [doc_id for doc_id, _ in kd.nearest(q_vec, k=10)]
        kd_ms = (time.perf_counter_ns() - t0) / 1_000_000

        ball = BallTree(vecs, leaf_size=4)
        t0 = time.perf_counter_ns()
        ball_res = [doc_id for doc_id, _ in ball.nearest(q_vec, k=10)]
        ball_ms = (time.perf_counter_ns() - t0) / 1_000_000

        hnsw = HNSWIndex(vecs, m=8, ef_construction=24)
        t0 = time.perf_counter_ns()
        hnsw_res = hnsw.search(q_vec, k=10, ef_search=32)
        hnsw_ms = (time.perf_counter_ns() - t0) / 1_000_000

        ivf = IVFIndex(vecs, clusters=8)
        t0 = time.perf_counter_ns()
        ivf_cands = sorted(
            ivf.search(q_vec, probes=3),
            key=lambda doc_id: sum((a - b) ** 2 for a, b in zip(q_vec, vecs[doc_id])),
        )[:10]
        ivf_ms = (time.perf_counter_ns() - t0) / 1_000_000

        pq = ProductQuantizer(subvectors=min(4, dim), codebooks=8)
        pq.fit(list(vecs.values()))
        pq_err = statistics.mean(pq.reconstruction_error(v) for v in list(vecs.values())[:20])

        rows.append({
            "dimension": dim,
            "kd_nodes_visited": kd.last_nodes_visited,
            "kd_ms": round(kd_ms, 4),
            "kd_recall10": round(len(set(kd_res) & exact_tied_set) / 10, 2),
            "ball_nodes_visited": ball.last_nodes_visited,
            "ball_ms": round(ball_ms, 4),
            "hnsw_visited": hnsw.last_visited,
            "hnsw_ms": round(hnsw_ms, 4),
            "hnsw_recall10": round(len(set(hnsw_res) & exact_tied_set) / 10, 2),
            "ivf_recall10": round(len(set(ivf_cands) & exact_tied_set) / 10, 2),
            "ivf_ms": round(ivf_ms, 4),
            "pq_mean_err": round(pq_err, 4),
        })
    _write_csv(RESULTS_DIR / "vector_benchmark.csv", rows)


def run_module5_benchmarks() -> None:
    events = load_events(DATA_DIR / "events.csv")
    rows = []
    for length in (100, 300, len(events)):
        sub = events[:length]
        rep = bounded_state_report(sub)
        pipe = StreamingPipeline().process(sub)
        rows.append({
            "stream_length": length,
            "analytics_state_bytes": rep["analytics_state_bytes"],
            "window_retained": pipe["window_events"],
            "duplicates_removed": pipe["duplicates_removed"],
            "late_events": pipe["late_events"],
            "lifetime_unique_hll": pipe["lifetime_unique_hll"],
            "drift_detected": pipe["drift"]["detected"],
        })
    _write_csv(RESULTS_DIR / "streaming_benchmark.csv", rows)


def run_module6_evaluation() -> None:
    products = load_products(DATA_DIR / "products_1000.csv")
    judgments = load_judged_queries(DATA_DIR / "judged_queries.csv")
    documents = {p["id"]: f"{p['title']} {p['description']}" for p in products}
    by_id = {p["id"]: p for p in products}
    lexical_idx = InvertedIndex(documents)

    rows = []
    for j in judgments:
        # Apply structured filters separately before/around text & vector ranking
        eligible = {
            p["id"]: f"{p['title']} {p['description']}"
            for p in products
            if (j.category is None or p["category"] == j.category)
            and (j.max_price is None or p["price"] <= j.max_price)
            and p["stock"] > 0
        }
        eligible_idx = InvertedIndex(eligible)
        lex_ids = [doc_id for doc_id, _ in eligible_idx.search(j.query, k=30)]
        den_ids = [doc_id for doc_id, _ in exhaustive_vector_search(j.query, eligible, k=30)]
        hyb_ids = reciprocal_rank_fusion([lex_ids, den_ids], k=60)[:30]
        cand_products = [by_id[doc_id] for doc_id in hyb_ids if doc_id in by_id]
        reranked_prods, _ = rerank_products(j.query, cand_products)
        reranked_ids = [p["id"] for p in reranked_prods]

        for method, ranking in (
            ("lexical", lex_ids),
            ("dense", den_ids),
            ("hybrid_rrf", hyb_ids),
            ("reranked", reranked_ids),
        ):
            rows.append({
                "query": j.query,
                "method": method,
                "mrr": round(mrr([j.relevant_ids], [ranking]), 6),
                "ndcg": round(ndcg(j.graded_relevance, ranking, k=10), 6),
            })
    _write_csv(RESULTS_DIR / "final_evaluation.csv", rows)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    run_module1_benchmarks()
    run_module2_benchmarks()
    run_module3_benchmarks()
    run_module4_benchmarks()
    run_module5_benchmarks()
    run_module6_evaluation()
    print("All module benchmarks and held-out evaluations generated in results/.")


if __name__ == "__main__":
    main()

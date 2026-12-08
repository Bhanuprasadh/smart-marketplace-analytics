"""Module 3, 4, 5, and Milestone/Artifact UI views."""

from __future__ import annotations

import streamlit as st

from smsrtas.models import Product, load_events
from smsrtas.module3_probabilistic import (
    BloomFilter,
    CountMinSketch,
    CountingBloomFilter,
    CuckooFilter,
    HyperLogLog,
    MinHash,
    MinHashLSH,
    MisraGries,
    SpaceSaving,
    TDigest,
    hamming_distance,
    jaccard,
    shingles,
    simhash,
)
from smsrtas.module4_vector import (
    HNSWIndex,
    IVFIndex,
    KDTree,
    ProductQuantizer,
    RandomProjectionLSH,
    ResidualQuantizer,
    filtered_vector_search,
    fixed_vector,
)
from smsrtas.module5_streaming import (
    LRUCache,
    StreamingPipeline,
    offline_optimal_paging,
)
from smsrtas.ui.common import DATA_DIR, MILESTONES_DIR, SESSIONS_DIR, load_csv_rows


def render_module3_tab(products: list[Product]) -> None:
    st.subheader("Module 3 — Probabilistic Summaries & Near-Duplicate Detection")
    bloom = BloomFilter(capacity=max(100, len(products)), false_positive_rate=0.01)
    for p in products:
        bloom.add(str(p["id"]))
    cuckoo = CuckooFilter(buckets=128, slots=4)
    cuckoo.insert("1")
    cbf = CountingBloomFilter(capacity=100)
    cbf.add("1")

    hll = HyperLogLog(10)
    cms = CountMinSketch.from_error_bounds(0.02, 0.01)
    td = TDigest(100)
    mg = MisraGries(5)
    ss = SpaceSaving(5)
    for idx, p in enumerate(products[:300]):
        hll.add(f"anon-{idx % 90}")
        cms.add(p["category"])
        mg.add(p["category"])
        ss.add(p["category"])
        td.add(float(p["price"]))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bloom FP Target", f"{bloom.theoretical_fp_rate():.4f}")
    c2.metric("HLL Unique Estimate", hll.count())
    c3.metric("CMS Electronics/Laptops", cms.estimate("Electronics/Laptops"))
    c4.metric("t-digest p95 Price", f"₹{td.quantile(0.95):,.0f}")

    st.markdown("#### Near-Duplicate Detection (MinHash LSH + Exact Jaccard + SimHash)")
    mh = MinHash(permutations=64, seed=42)
    lsh = MinHashLSH(bands=16, rows_per_band=4)
    by_id = {p["id"]: p for p in products}
    for p in products[:150]:
        lsh.add(p["id"], mh.signature(shingles(f"{p['title']} {p['description']}", 3)))
    dup_rows = []
    for left, right in sorted(lsh.candidate_pairs())[:15]:
        t1 = f"{by_id[left]['title']} {by_id[left]['description']}"
        t2 = f"{by_id[right]['title']} {by_id[right]['description']}"
        j = jaccard(shingles(t1, 3), shingles(t2, 3))
        if j >= 0.5:
            dup_rows.append({
                "left_id": left,
                "right_id": right,
                "left_title": by_id[left]["title"],
                "right_title": by_id[right]["title"],
                "exact_jaccard": round(j, 3),
                "simhash_hamming": hamming_distance(simhash(t1), simhash(t2)),
            })
    if dup_rows:
        st.dataframe(dup_rows, width="stretch", hide_index=True)

    st.markdown("#### Heavy Hitters (Misra-Gries vs Space-Saving)")
    st.write({"MisraGries": mg.ranked(), "SpaceSaving": ss.ranked()})

    adv = load_csv_rows("advanced_benchmark.csv")
    if adv:
        st.dataframe(adv, width="stretch", hide_index=True)


def render_module4_tab(products: list[Product]) -> None:
    st.subheader("Module 4 — Vector Retrieval, ANN Indexes & Prefilter vs Postfilter")
    q = st.text_input("Semantic Vector Query", value="portable computer", key="m4_q")
    max_p = st.slider("Restrictive Max Price (Prefilter vs Postfilter)", 20000, 90000, 42000, 2000, key="m4_p")
    pre = filtered_vector_search(q, products, category="Electronics/Laptops", max_price=max_p, k=5, strategy="prefilter")
    post = filtered_vector_search(q, products, category="Electronics/Laptops", max_price=max_p, k=5, strategy="postfilter", ann_pool=25)

    c1, c2 = st.columns(2)
    c1.metric("Prefilter Returned (k=5)", len(pre))
    c2.metric("Postfilter Returned (pool=25)", len(post))

    vecs = {p["id"]: fixed_vector(f"{p['title']} {p['description']}", 16) for p in products[:100]}
    qv = fixed_vector(q, 16)
    kd = KDTree(vecs)
    kd_res = kd.nearest(qv, k=5)
    hnsw = HNSWIndex(vecs, m=8, ef_construction=20)
    hnsw_res = hnsw.search(qv, k=5, ef_search=24)
    ivf = IVFIndex(vecs, clusters=6)
    ivf_res = ivf.search(qv, probes=2)
    lsh = RandomProjectionLSH(dimension=16, tables=6, bands=4)
    for pid, v in vecs.items():
        lsh.add(pid, v)
    pq = ProductQuantizer(subvectors=4, codebooks=8)
    pq.fit(list(vecs.values()))
    rq = ResidualQuantizer(subvectors=4, codebooks=8)
    rq.fit(list(vecs.values()))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("KD Visited (of 100)", kd.last_nodes_visited)
    m2.metric("HNSW Visited", hnsw.last_visited)
    m3.metric("IVF Candidates", len(ivf_res))
    m4.metric("PQ vs RQ Err", f"{pq.reconstruction_error(qv):.3f} / {rq.reconstruction_error(qv):.3f}")
    st.write(f"KD Top-5 IDs: `{[x[0] for x in kd_res]}` | HNSW Top-5 IDs: `{hnsw_res}` | LSH Candidates: `{len(lsh.candidates(qv))}`")

    vb = load_csv_rows("vector_benchmark.csv")
    if vb:
        st.dataframe(vb, width="stretch", hide_index=True)


def render_module5_tab() -> None:
    st.subheader("Module 5 — Streaming Bounded State, Replay, Paging & Drift Detection")
    events_path = DATA_DIR / "events.csv"
    if not events_path.exists():
        st.warning("events.csv not found.")
        return
    events = load_events(events_path)
    pipe = StreamingPipeline().process(events)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Window Events", pipe["window_events"])
    c2.metric("Duplicates Removed", pipe["duplicates_removed"])
    c3.metric("Lifetime Unique (HLL)", pipe["lifetime_unique_hll"])
    c4.metric("Demand Drift Detected", str(pipe["drift"]["detected"]))
    st.json(pipe)

    st.markdown("#### Session 29: Online LRU vs Belady Offline Optimal Paging")
    seq = ["p1", "p2", "p3", "p2", "p1", "p4", "p1", "p2"]
    lru = LRUCache(capacity=2)
    faults = 0
    for item in seq:
        if lru.get(item) is None:
            faults += 1
            lru.put(item, item)
    opt = offline_optimal_paging(seq, capacity=2)
    st.write(f"Sequence `{seq}` (cap=2): LRU faults = `{faults}`, Belady optimal faults = `{opt}`, ratio = `{faults / opt:.2f}`")

    sb = load_csv_rows("streaming_benchmark.csv")
    if sb:
        st.dataframe(sb, width="stretch", hide_index=True)


def render_milestones_tab() -> None:
    st.subheader("Six Milestone Releases, Held-Out Evaluation & 36 Session Artifacts")
    m_rows = load_csv_rows("milestone_reports.csv")
    if m_rows:
        st.markdown("#### Six Milestone Reports (M1–M6)")
        st.dataframe(m_rows, width="stretch", hide_index=True)

    e_rows = load_csv_rows("final_evaluation.csv")
    if e_rows:
        st.markdown("#### Held-Out Retrieval Evaluation (`final_evaluation.csv`)")
        st.dataframe(e_rows, width="stretch", hide_index=True)

    a_rows = load_csv_rows("final_acceptance.csv")
    if a_rows:
        st.markdown("#### M6 Final Acceptance Checks")
        st.dataframe(a_rows, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Explore Session Artifacts (`L01_T01` – `L36_T36`)")
    session_files = sorted(SESSIONS_DIR.glob("L*_T*.md"))
    if session_files:
        chosen = st.selectbox("Select Session Artifact", [f.stem for f in session_files], key="art_select")
        st.markdown((SESSIONS_DIR / f"{chosen}.md").read_text(encoding="utf-8"))
    milestone_files = sorted(MILESTONES_DIR.glob("M*_report.md"))
    if milestone_files:
        m_chosen = st.selectbox("Select Milestone Markdown Report", [f.stem for f in milestone_files], key="ms_select")
        st.markdown((MILESTONES_DIR / f"{m_chosen}.md").read_text(encoding="utf-8"))

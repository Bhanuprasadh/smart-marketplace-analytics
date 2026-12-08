"""Module 1 & Module 2 interactive dashboards."""

from __future__ import annotations

import streamlit as st

from smsrtas.models import Product
from smsrtas.module1_baseline import DynamicBuffer, estimate_scan_costs, fingerprint_duplicates, naive_duplicates
from smsrtas.module2_exact import (
    FenwickTree,
    HLDCategoryTree,
    LazySegmentTree,
    LinkCutTree,
    OfflineRangeDistinct,
    PersistentSegmentTree,
    SuffixArrayIndex,
    SuffixAutomatonIndex,
)
from smsrtas.ui.common import load_csv_rows


def render_module1_tab() -> None:
    st.subheader("Module 1 — Baseline, Hardware, Amortised, Fingerprints & Batch Selection")
    n_demo = st.slider("Cost-Model Catalogue Size N", 20, 100000, 1000, step=100, key="m1_n")
    cost = estimate_scan_costs(n_demo)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RAM Ops", f"{cost.ram_operations:,}")
    c2.metric("Block Transfers (B=16)", f"{cost.block_transfers:,}")
    c3.metric("Parallel Work", f"{cost.parallel_work:,}")
    c4.metric("Parallel Span", f"{cost.parallel_span:,}")

    with st.expander("Session 2 & 5 & 6 Benchmark Evidence", expanded=True):
        hw = load_csv_rows("hardware_benchmark.csv")
        if hw:
            st.markdown("**Sequential vs Indirect Access (`hardware_benchmark.csv`)**")
            st.dataframe(hw, width="stretch", hide_index=True)
        opt = load_csv_rows("optimization.csv")
        if opt:
            st.markdown("**Profiling-Driven Indexing (`optimization.csv`)**")
            st.dataframe(opt, width="stretch", hide_index=True)
        batch = load_csv_rows("batch_benchmark.csv")
        if batch:
            st.markdown("**Batch Throughput & Latency (`batch_benchmark.csv`)**")
            st.dataframe(batch, width="stretch", hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Session 3: Dynamic Buffer Amortised Trace")
        buf = DynamicBuffer()
        rows = [buf.trace_append(i) for i in range(16)]
        st.dataframe(rows, width="stretch", hide_index=True)
    with col_b:
        st.markdown("#### Session 4: Fingerprint Collision Test")
        bits = st.selectbox("Fingerprint Bit Width", [4, 8, 16, 32, 64], index=0, key="fp_bits")
        sample = [f"item-{i}" for i in range(30)] + ["item-0", "item-3"]
        exp, naive_cmp = naive_duplicates(sample)
        dups, hash_cmp, cols = fingerprint_duplicates(sample, bits=bits)
        st.write(f"Exact duplicates={exp} | Observed={dups} | Naive comparisons={naive_cmp} | Hash comparisons={hash_cmp} | Collisions={cols}")


def render_module2_tab(products: list[Product]) -> None:
    st.subheader("Module 2 — Exact Range, Persistence, Substring, Category Trees & Offline Queries")
    t_range, t_pers, t_sub, t_tree, t_mo = st.tabs([
        "Range & Lazy Trees (S7)",
        "Persistent Snapshots (S8)",
        "Suffix Array & Automaton (S9-10)",
        "HLD & Link-Cut Tree (S11)",
        "Offline Mo & Sqrt (S12)",
    ])

    with t_range:
        stocks = [p["stock"] for p in products[:20]]
        fw = FenwickTree(stocks)
        seg = LazySegmentTree(stocks)
        l, r = st.slider("Range [L, R]", 0, len(stocks) - 1, (2, 10), key="m2_range")
        delta = st.number_input("Range Add Delta (Lazy Segment Tree)", -5, 20, 2, key="m2_delta")
        seg.range_add(l, r, int(delta))
        c1, c2 = st.columns(2)
        c1.metric("Fenwick Range Sum (original)", fw.range_sum(l, r))
        c2.metric("Lazy Segment Range Sum (updated)", seg.range_sum(l, r))
        rb = load_csv_rows("range_benchmark.csv")
        if rb:
            st.dataframe(rb, width="stretch", hide_index=True)

    with t_pers:
        base = [p["stock"] for p in products[:12]]
        pst = PersistentSegmentTree(base)
        v1 = pst.update(0, 0, -base[0])
        v2 = pst.update(v1, 1, 10)
        p1, p2, p3 = st.columns(3)
        p1.metric("V0 Total Stock (first 12)", pst.range_sum(0, 0, 11))
        p2.metric("V1 Total (ID 1 zeroed)", pst.range_sum(v1, 0, 11))
        p3.metric("V2 Total (ID 2 +10)", pst.range_sum(v2, 0, 11))
        pb = load_csv_rows("persistence_benchmark.csv")
        if pb:
            st.dataframe(pb, width="stretch", hide_index=True)

    with t_sub:
        pattern = st.text_input("Substring Pattern", value="programming", key="m2_sub")
        docs = {p["id"]: p["description"] for p in products[:200]}
        sa = SuffixArrayIndex(docs)
        sam = SuffixAutomatonIndex(docs)
        sa_hits = sa.search(pattern)
        sam_hits = sam.search(pattern)
        c1, c2, c3 = st.columns(3)
        c1.metric("Suffix Array Matches", len(sa_hits))
        c2.metric("Suffix Automaton Matches", len(sam_hits))
        c3.metric("Exact Parity", str(sa_hits == sam_hits))
        sb = load_csv_rows("suffix_benchmark.csv")
        if sb:
            st.dataframe(sb, width="stretch", hide_index=True)

    with t_tree:
        parent = {"Root": None, "Electronics": "Root", "Laptops": "Electronics", "Phones": "Electronics", "Home": "Root", "Furniture": "Home"}
        vals = {"Root": 1, "Electronics": 2, "Laptops": 10, "Phones": 20, "Home": 3, "Furniture": 30}
        hld = HLDCategoryTree(parent, vals)
        lct = LinkCutTree(vals)
        for ch, pa in parent.items():
            if pa is not None:
                lct.link(ch, pa)
        move_laptops = st.checkbox("Reparent Laptops -> Home in Link-Cut Tree", value=False)
        if move_laptops:
            lct.cut("Laptops", "Electronics")
            lct.link("Laptops", "Home")
        c1, c2 = st.columns(2)
        c1.metric("Static HLD Path Sum (Laptops <-> Furniture)", hld.path_sum("Laptops", "Furniture"))
        c2.metric("Dynamic Link-Cut Path Sum (Laptops <-> Furniture)", lct.path_sum("Laptops", "Furniture"))

    with t_mo:
        arr = [p["category"].__hash__() % 10 for p in products[:60]]
        queries = [(0, 15), (10, 45), (20, 59)]
        off = OfflineRangeDistinct(arr)
        mo_ans = off.mo_counts(queries)
        sqrt_ans = [off.square_root_counts(l, r) for l, r in queries]
        st.write(f"Mo distinct counts: `{mo_ans}` (pointer movements={off.movements}) | Sqrt block counts: `{sqrt_ans}`")

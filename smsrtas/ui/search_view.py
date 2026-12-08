"""Customer Search, Hybrid Retrieval, Reranking, Cache & Shards view."""

from __future__ import annotations

import time
import streamlit as st

from smsrtas.models import Product
from smsrtas.module1_baseline import build_category_index, indexed_search, linear_search
from smsrtas.module4_vector import filtered_vector_search
from smsrtas.module6_production import (
    InvertedIndex,
    ShardedSearchEngine,
    VersionAwareQueryCache,
    reciprocal_rank_fusion,
    rerank_products,
)


def render_search_tab(products: list[Product], catalogue_version: int) -> None:
    st.subheader("Customer Search, Hybrid Retrieval & Reranking")
    categories = ["All"] + sorted({p["category"] for p in products})
    c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
    query = c1.text_input("Search Query", value="lightweight laptop for programming", key="cust_query")
    category = c2.selectbox("Category Filter", categories, index=categories.index("Electronics/Laptops") if "Electronics/Laptops" in categories else 0, key="cust_cat")
    max_price = c3.slider("Max Price (INR)", 5000, 100000, 60000, 5000, key="cust_price")
    mode = c4.selectbox(
        "Retrieval Engine",
        ["Hybrid RRF + Rerank", "Lexical BM25", "Dense Vector (Prefilter)", "Indexed Filter Scan", "Linear Baseline Scan"],
        key="cust_mode",
    )

    if "version_cache" not in st.session_state:
        st.session_state["version_cache"] = VersionAwareQueryCache(max_entries=128)
    cache: VersionAwareQueryCache = st.session_state["version_cache"]

    sim_version = st.number_input(
        "Active Catalogue Version (bump to test cache invalidation)",
        min_value=1,
        max_value=999,
        value=catalogue_version,
        key="sim_cat_ver",
    )

    cache_key = cache.key(f"{mode}:{query}", category, max_price, int(sim_version))
    t0 = time.perf_counter_ns()
    cached_ids = cache.get(cache_key)
    by_id = {p["id"]: p for p in products}

    stage_note = ""
    if cached_ids is not None:
        ranked_products = [by_id[pid] for pid in cached_ids if pid in by_id]
        stage_note = f"Cache HIT at catalogue version {sim_version}"
    else:
        if mode == "Linear Baseline Scan":
            if category == "All":
                ranked_products = [p for p in products if p["price"] <= max_price and p["stock"] > 0]
            else:
                ranked_products, _ = linear_search(products, max_price, category)
        elif mode == "Indexed Filter Scan":
            idx = build_category_index(products)
            if category == "All":
                ranked_products = [p for p in products if p["price"] <= max_price and p["stock"] > 0]
            else:
                ranked_products, _ = indexed_search(idx, max_price, category)
        else:
            eligible_docs = {
                p["id"]: f"{p['title']} {p['description']}"
                for p in products
                if p["stock"] > 0
                and (category == "All" or p["category"] == category)
                and p["price"] <= max_price
            }
            if mode == "Lexical BM25":
                inv = InvertedIndex(eligible_docs)
                ranked_products = [by_id[pid] for pid, _ in inv.search(query, k=30)]
            elif mode == "Dense Vector (Prefilter)":
                vec_res = filtered_vector_search(query, products, category=category, max_price=max_price, k=30, strategy="prefilter")
                ranked_products = [p for p, _ in vec_res]
            else:
                inv = InvertedIndex(eligible_docs)
                lex_ids = [pid for pid, _ in inv.search(query, k=30)]
                den_ids = [p["id"] for p, _ in filtered_vector_search(query, products, category=category, max_price=max_price, k=30, strategy="prefilter")]
                fused_ids = reciprocal_rank_fusion([lex_ids, den_ids], k=60)[:30]
                cands = [by_id[pid] for pid in fused_ids if pid in by_id]
                ranked_products, rerank_ms = rerank_products(query, cands)
                stage_note = f"Cache MISS (stored for v{sim_version}) | Reranker stage: {rerank_ms:.3f} ms"
        if not stage_note:
            stage_note = f"Cache MISS (stored for v{sim_version})"
        cache.put(cache_key, [p["id"] for p in ranked_products])

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Results Returned", len(ranked_products))
    m2.metric("Query Time", f"{elapsed_ms:.3f} ms")
    m3.metric("Cache Hits / Misses", f"{cache.hits} / {cache.misses}")
    m4.metric("Catalogue Version", f"v{sim_version}")
    st.caption(stage_note)

    if ranked_products:
        st.dataframe(ranked_products[:25], width="stretch", hide_index=True)
    else:
        st.info("No in-stock products matched your query and structured filters.")

    st.divider()
    st.subheader("Sharded Search & Replica Failover Check (Session 35)")
    fail_shard0_rep0 = st.checkbox("Simulate replica failure on Shard 0 / Replica 0", value=False)
    docs = {p["id"]: f"{p['title']} {p['description']}" for p in products}
    sharded = ShardedSearchEngine(docs, num_shards=4, replicas_per_shard=2)
    if fail_shard0_rep0:
        sharded.fail_replica(0, 0)
    sh_out = sharded.search(query, k=5)
    unsharded = InvertedIndex(docs).search(query, k=5)
    s1, s2 = st.columns(2)
    s1.metric("Exact Parity with Unsharded BM25", str(sh_out["results"] == unsharded))
    s2.write(f"Active shard-replica routes: `{sh_out['used_replicas']}`")


import csv
import time
from pathlib import Path

import streamlit as st

from algorithms import load_products
from suffix_array import (
    SuffixArrayIndex,
    naive_substring_search,
)


BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def get_suffix_index(
    file_path: str,
    modified_ns: int,
):

    products = load_products(file_path)

    descriptions = {
        product["id"]: product["description"]
        for product in products
    }

    start = time.perf_counter_ns()

    index = SuffixArrayIndex(descriptions)

    build_ms = (
        time.perf_counter_ns() - start
    ) / 1_000_000

    return products, descriptions, index, build_ms


def render_suffix_dashboard() -> None:

    st.header("Marketplace Substring Search")

    search_tab, analysis_tab, benchmark_tab = st.tabs(
        [
            "Substring Search",
            "Suffix Array & LCP",
            "Performance",
        ]
    )

    size = st.selectbox(
        "Text Search Catalogue Size",
        [20, 1000],
        index=1,
    )

    path = BASE_DIR / "data" / f"products_{size}.csv"

    if not path.exists():

        st.error("Catalogue file not found.")
        return

    products, descriptions, index, build_ms = (
        get_suffix_index(
            str(path),
            path.stat().st_mtime_ns,
        )
    )

    with search_tab:

        query = st.text_input(
            "Search Product Descriptions",
            placeholder="Enter a word or substring",
        )

        algorithm = st.radio(
            "Text Search Algorithm",
            ["Suffix Array", "Naive Search"],
            horizontal=True,
        )

        start = time.perf_counter_ns()

        if algorithm == "Suffix Array":

            matches = index.search(query)

        else:

            matches = naive_substring_search(
                descriptions,
                query,
            )

        latency = (
            time.perf_counter_ns() - start
        ) / 1_000_000

        matched_ids = set(matches)

        results = [
            product
            for product in products
            if product["id"] in matched_ids
        ]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Products", len(products))
        col2.metric("Matches", len(matches))

        col3.metric(
            "Search Latency",
            f"{latency:.4f} ms",
        )

        col4.metric(
            "Index Build Time",
            f"{build_ms:.2f} ms",
        )

        if query:

            expected = naive_substring_search(
                descriptions,
                query,
            )

            if matches == expected:
                st.success("Correctness verification passed.")
            else:
                st.error("Search result mismatch.")

            if results:

                st.dataframe(
                    results,
                    width="stretch",
                    hide_index=True,
                )

            else:
                st.info("No matching products.")

        else:
            st.info("Enter a substring to search.")

        st.caption(
            "Search latency excludes index construction, "
            "oracle verification and product table generation."
        )

    with analysis_tab:

        st.subheader("Suffix Array and LCP Analysis")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Text Length",
            f"{len(index.text):,}",
        )

        col2.metric(
            "Suffix Count",
            f"{len(index.sa):,}",
        )

        col3.metric(
            "Maximum LCP",
            max(index.lcp, default=0),
        )

        example = st.text_input(
            "Example Text",
            value="banana",
            max_chars=100,
        )

        from suffix_array import (
            build_suffix_array,
            build_lcp,
        )

        sa = build_suffix_array(example)

        lcp = build_lcp(example, sa)

        rows = [
            {
                "rank": rank,
                "position": position,
                "suffix": example[position:],
                "lcp": lcp[rank],
            }
            for rank, position in enumerate(sa)
        ]

        st.dataframe(
            rows,
            width="stretch",
            hide_index=True,
        )

        if rows:

            st.bar_chart(
                rows,
                x="rank",
                y="lcp",
            )

        st.caption(
            "LCP stores the common prefix length "
            "with the previous sorted suffix."
        )

    with benchmark_tab:

        st.subheader("Substring Search Performance")

        benchmark_path = (
            BASE_DIR
            / "results"
            / "suffix_benchmark.csv"
        )

        if not benchmark_path.exists():

            st.info("Run suffix_benchmark.py first.")
            return

        integer_fields = {
            "size",
            "text_length",
            "queries",
            "suffix_count",
            "max_lcp",
        }

        with benchmark_path.open(newline="") as file:

            rows = [
                {
                    key: (
                        value.lower() == "true"
                        if key == "correctness"
                        else int(value)
                        if key in integer_fields
                        else float(value)
                    )
                    for key, value in row.items()
                }
                for row in csv.DictReader(file)
            ]

        if not rows:
            st.info("No benchmark results.")
            return

        best = max(
            rows,
            key=lambda row: row["speedup"],
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Maximum Speedup",
            f"{best['speedup']}x",
        )

        col2.metric(
            "Largest Indexed Text",
            f"{max(r['text_length'] for r in rows):,}",
        )

        col3.metric(
            "Verified Configurations",
            sum(bool(r["correctness"]) for r in rows),
        )

        st.dataframe(
            rows,
            width="stretch",
            hide_index=True,
        )

        st.markdown("#### Query Execution Time")

        st.line_chart(
            rows,
            x="size",
            y=["baseline_ms", "indexed_ms"],
        )

        st.markdown("#### Index Construction Cost")

        st.line_chart(
            rows,
            x="size",
            y="build_ms",
        )

        st.markdown("#### Speedup Comparison")

        st.bar_chart(
            rows,
            x="size",
            y=["speedup", "end_to_end_speedup"],
        )

        if all(r["correctness"] for r in rows):

            st.success(
                "All benchmark configurations passed."
            )


import csv
import time
from pathlib import Path

import streamlit as st

from algorithms import load_products

from suffix_array import (
    SuffixArrayIndex,
    build_suffix_array,
    build_lcp,
    naive_substring_search,
)

from suffix_automaton import (
    SuffixAutomaton,
    SuffixAutomatonIndex,
)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


# ==================================================
# Cached Catalogue and Index Construction
# ==================================================


@st.cache_data
def get_catalogue(
    file_path: str,
    modified_ns: int,
):

    products = load_products(file_path)

    descriptions = {
        product["id"]: product["description"]
        for product in products
    }

    return products, descriptions


@st.cache_resource(max_entries=4)
def get_suffix_index(
    file_path: str,
    modified_ns: int,
):

    _, descriptions = get_catalogue(
        file_path,
        modified_ns,
    )

    start = time.perf_counter_ns()

    index = SuffixArrayIndex(descriptions)

    build_ms = (
        time.perf_counter_ns() - start
    ) / 1_000_000

    return index, build_ms


@st.cache_resource(max_entries=4)
def get_automaton_index(
    file_path: str,
    modified_ns: int,
):

    _, descriptions = get_catalogue(
        file_path,
        modified_ns,
    )

    start = time.perf_counter_ns()

    index = SuffixAutomatonIndex(descriptions)

    build_ms = (
        time.perf_counter_ns() - start
    ) / 1_000_000

    return index, build_ms


# ==================================================
# Benchmark Data Loader
# ==================================================


def load_benchmark(
    filename: str,
    integer_fields: set[str],
):

    path = RESULTS_DIR / filename

    if not path.exists():
        return []

    with path.open(newline="") as file:

        return [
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


# ==================================================
# Substring Search
# ==================================================


def render_substring_search(
    products,
    descriptions,
    file_path,
    modified_ns,
):

    st.subheader("Product Description Search")

    query = st.text_input(
        "Search Product Descriptions",
        placeholder="Enter a word or substring",
        key="substring_query",
    )

    algorithm = st.radio(
        "Text Search Algorithm",
        [
            "Suffix Array",
            "Suffix Automaton",
            "Naive Search",
        ],
        horizontal=True,
        key="substring_algorithm",
    )

    active_index = None
    build_ms = 0.0

    if algorithm == "Suffix Array":

        active_index, build_ms = get_suffix_index(
            file_path,
            modified_ns,
        )

    elif algorithm == "Suffix Automaton":

        active_index, build_ms = get_automaton_index(
            file_path,
            modified_ns,
        )

    start = time.perf_counter_ns()

    if active_index is None:

        matches = naive_substring_search(
            descriptions,
            query,
        )

    else:

        matches = active_index.search(query)

    latency = (
        time.perf_counter_ns() - start
    ) / 1_000_000

    matched_ids = set(matches)

    results = [
        product
        for product in products
        if product["id"] in matched_ids
    ]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Catalogue Products",
        len(products),
    )

    c2.metric(
        "Matching Products",
        len(matches),
    )

    c3.metric(
        "Search Latency",
        f"{latency:.4f} ms",
    )

    c4.metric(
        "Index Build Time",
        f"{build_ms:.2f} ms",
    )

    if algorithm == "Suffix Array":

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Indexed Characters",
            f"{len(active_index.text):,}",
        )

        c2.metric(
            "Suffix Count",
            f"{len(active_index.sa):,}",
        )

        c3.metric(
            "Maximum LCP",
            max(active_index.lcp, default=0),
        )

    elif algorithm == "Suffix Automaton":

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Automaton States",
            f"{active_index.state_count:,}",
        )

        c2.metric(
            "Transitions",
            f"{active_index.transition_count:,}",
        )

        c3.metric(
            "Clone States",
            f"{active_index.clone_count:,}",
        )

    if not query:

        st.info("Enter a substring to search.")

    else:

        expected = naive_substring_search(
            descriptions,
            query,
        )

        if matches == expected:

            st.success(
                "Correctness verification passed."
            )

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

    st.caption(
        "Search latency excludes index construction, "
        "correctness verification and result materialisation. "
        "Index build time represents the original cached "
        "construction time."
    )


# ==================================================
# Suffix Array and LCP Analysis
# ==================================================


def render_suffix_analysis():

    st.subheader("Suffix Array and LCP Analysis")

    example = st.text_input(
        "Example Text",
        value="banana",
        max_chars=100,
        key="suffix_example_text",
    )

    sa = build_suffix_array(example)

    lcp = build_lcp(example, sa)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Text Length",
        len(example),
    )

    c2.metric(
        "Suffix Count",
        len(sa),
    )

    c3.metric(
        "Maximum LCP",
        max(lcp, default=0),
    )

    rows = [
        {
            "rank": rank,
            "position": position,
            "suffix": example[position:],
            "lcp": lcp[rank],
        }
        for rank, position in enumerate(sa)
    ]

    if rows:

        st.dataframe(
            rows,
            width="stretch",
            hide_index=True,
        )

        st.markdown("#### LCP Distribution")

        st.bar_chart(
            rows,
            x="rank",
            y="lcp",
        )

    else:

        st.info("Enter text to construct a suffix array.")

    st.caption(
        "LCP represents the common prefix length "
        "with the previous lexicographically sorted suffix."
    )

    st.markdown("#### Algorithm Complexity")

    st.table([
        {
            "Operation": "Suffix Array Construction",
            "Complexity": "O(N log² N)",
        },
        {
            "Operation": "Kasai LCP Construction",
            "Complexity": "O(N)",
        },
        {
            "Operation": "Binary Search Lookup",
            "Complexity": "O(m log N)",
        },
        {
            "Operation": "Index Storage",
            "Complexity": "O(N)",
        },
    ])

    st.caption(
        "Lookup complexity excludes occurrence collection "
        "and sorting of matching product IDs."
    )


# ==================================================
# Suffix Automaton Analysis
# ==================================================


def render_automaton_analysis():

    st.subheader("Suffix Automaton Analysis")

    example = st.text_input(
        "Automaton Example Text",
        value="abb",
        max_chars=100,
        key="automaton_example_text",
    )

    sam = SuffixAutomaton(example)

    transition_count = sum(
        len(state.transitions)
        for state in sam.states
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "States",
        len(sam.states),
    )

    c2.metric(
        "Transitions",
        transition_count,
    )

    c3.metric(
        "Clone States",
        sam.clone_count,
    )

    c4.metric(
        "Distinct Substrings",
        sam.distinct_substrings(),
    )

    rows = []

    for state_id, state in enumerate(sam.states):

        transitions = ", ".join(
            f"{char!r} -> {target}"
            for char, target in sorted(
                state.transitions.items()
            )
        )

        rows.append({
            "state": state_id,
            "length": state.length,
            "suffix_link": state.link,
            "transitions": transitions or "-",
        })

    st.markdown("#### State Transition Table")

    st.dataframe(
        rows,
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### Substring Membership Test")

    pattern = st.text_input(
        "Test Pattern",
        value="bb",
        key="automaton_test_pattern",
    )

    if pattern:

        if sam.contains(pattern):

            st.success(
                f"Substring {pattern!r} exists."
            )

        else:

            st.warning(
                f"Substring {pattern!r} does not exist."
            )

        state = 0
        traversal = [0]

        for char in pattern:

            next_state = sam.states[
                state
            ].transitions.get(char)

            if next_state is None:

                st.caption(
                    f"No transition for {char!r} "
                    f"from state {state}."
                )

                break

            state = next_state
            traversal.append(state)

        st.write(
            "State traversal:",
            " → ".join(
                f"S{i}" for i in traversal
            ),
        )

        expected = pattern in example

        if sam.contains(pattern) == expected:

            st.success(
                "Membership verification passed."
            )

        else:

            st.error("Membership result mismatch.")

    else:

        st.info("Enter a nonempty test pattern.")

    st.markdown("#### Algorithm Complexity")

    st.table([
        {
            "Operation": "Single Document Construction",
            "Complexity": "Expected O(n)",
        },
        {
            "Operation": "Single Document Membership",
            "Complexity": "Expected O(m)",
        },
        {
            "Operation": "Catalogue Membership Checks",
            "Complexity": "Expected O(Dm)",
        },
        {
            "Operation": "Catalogue Index Storage",
            "Complexity": "O(N + D)",
        },
    ])

    st.caption(
        "D is the number of documents, N is the total "
        "description length, n is a single document length, "
        "and m is the query length. Result sorting is excluded."
    )


# ==================================================
# Session 9 Benchmark
# ==================================================


def render_suffix_benchmark():

    st.subheader("Suffix Array Performance")

    rows = load_benchmark(
        "suffix_benchmark.csv",
        {
            "size",
            "text_length",
            "queries",
            "suffix_count",
            "max_lcp",
        },
    )

    if not rows:

        st.info("Run suffix_benchmark.py first.")
        return

    best = max(
        rows,
        key=lambda row: row["speedup"],
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Maximum Query Speedup",
        f"{best['speedup']:.2f}x",
    )

    c2.metric(
        "Largest Indexed Text",
        f"{max(r['text_length'] for r in rows):,}",
    )

    c3.metric(
        "Verified Configurations",
        f"{sum(r['correctness'] for r in rows)}/{len(rows)}",
    )

    st.dataframe(
        rows,
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### Query Execution Time (ms)")

    st.line_chart(
        rows,
        x="size",
        y=[
            "baseline_ms",
            "indexed_ms",
        ],
    )

    st.markdown("#### Index Construction Time (ms)")

    st.line_chart(
        rows,
        x="size",
        y="build_ms",
    )

    st.markdown("#### Speedup Comparison")

    st.bar_chart(
        rows,
        x="size",
        y=[
            "speedup",
            "end_to_end_speedup",
        ],
    )

    st.markdown("#### Maximum LCP Growth")

    st.line_chart(
        rows,
        x="size",
        y="max_lcp",
    )

    if all(row["correctness"] for row in rows):

        st.success(
            "All suffix array configurations passed."
        )


# ==================================================
# Session 10 Comparative Benchmark
# ==================================================


def render_automaton_benchmark():

    st.subheader("Comparative Text Search Benchmark")

    rows = load_benchmark(
        "automaton_benchmark.csv",
        {
            "size",
            "queries",
            "text_length",
            "suffix_count",
            "automaton_states",
            "automaton_transitions",
            "automaton_clones",
        },
    )

    if not rows:

        st.info("Run automaton_benchmark.py first.")
        return

    largest = max(
        rows,
        key=lambda row: row["size"],
    )

    memory_reduction = (
        1
        - largest["suffix_array_memory_kib"]
        / largest["automaton_memory_kib"]
    ) * 100

    query_speedup = (
        largest["automaton_ms"]
        / largest["suffix_array_ms"]
    )

    construction_speedup = (
        largest["suffix_array_build_ms"]
        / largest["automaton_build_ms"]
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Algorithms Compared",
        3,
    )

    c2.metric(
        "Largest Catalogue",
        f"{largest['size']:,}",
    )

    c3.metric(
        "Maximum Automaton States",
        f"{largest['automaton_states']:,}",
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "SA Memory Reduction vs SAM",
        f"{memory_reduction:.2f}%",
    )

    c2.metric(
        "SA Query Speedup vs SAM",
        f"{query_speedup:.2f}x",
    )

    c3.metric(
        "SAM Build Speedup vs SA",
        f"{construction_speedup:.2f}x",
    )

    st.caption(
        "Comparative metrics refer to the largest "
        "benchmark configuration."
    )

    st.dataframe(
        rows,
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### Query Execution Time (ms)")

    st.line_chart(
        rows,
        x="size",
        y=[
            "naive_ms",
            "suffix_array_ms",
            "automaton_ms",
        ],
    )

    st.markdown("#### Index Construction Time (ms)")

    st.bar_chart(
        rows,
        x="size",
        y=[
            "suffix_array_build_ms",
            "automaton_build_ms",
        ],
    )

    st.markdown("#### Retained Memory (KiB)")

    st.bar_chart(
        rows,
        x="size",
        y=[
            "suffix_array_memory_kib",
            "automaton_memory_kib",
        ],
    )

    st.markdown("#### Peak Memory (KiB)")

    st.bar_chart(
        rows,
        x="size",
        y=[
            "suffix_array_peak_kib",
            "automaton_peak_kib",
        ],
    )

    st.markdown("#### Index Structure Growth")

    st.line_chart(
        rows,
        x="size",
        y=[
            "suffix_count",
            "automaton_states",
            "automaton_transitions",
        ],
    )

    st.markdown("#### Clone State Growth")

    st.bar_chart(
        rows,
        x="size",
        y="automaton_clones",
    )

    st.markdown("#### Query Speedup Against Naive Search")

    st.bar_chart(
        rows,
        x="size",
        y=[
            "suffix_array_speedup",
            "automaton_speedup",
        ],
    )

    if all(row["correctness"] for row in rows):

        st.success(
            "All three algorithms returned identical results."
        )

    st.caption(
        "Memory measurements represent traced Python "
        "allocations rather than total process memory."
    )

    render_workload_simulator(rows)


# ==================================================
# Workload and Algorithm Selection Simulator
# ==================================================


def render_workload_simulator(rows):

    st.markdown("#### Workload Simulator")

    sizes = sorted({
        row["size"]
        for row in rows
    })

    size = st.selectbox(
        "Simulated Catalogue Size",
        sizes,
        index=len(sizes) - 1,
        key="text_simulation_size",
    )

    query_count = st.slider(
        "Number of Search Requests",
        min_value=100,
        max_value=20000,
        value=5000,
        step=100,
        key="text_simulation_queries",
    )

    selected = next(
        row
        for row in rows
        if row["size"] == size
    )

    factor = query_count / selected["queries"]

    estimates = {
        "Naive Search": (
            selected["naive_ms"] * factor
        ),
        "Suffix Array": (
            selected["suffix_array_build_ms"]
            + selected["suffix_array_ms"] * factor
        ),
        "Suffix Automaton": (
            selected["automaton_build_ms"]
            + selected["automaton_ms"] * factor
        ),
    }

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Naive Search",
        f"{estimates['Naive Search']:.2f} ms",
    )

    c2.metric(
        "Suffix Array",
        f"{estimates['Suffix Array']:.2f} ms",
    )

    c3.metric(
        "Suffix Automaton",
        f"{estimates['Suffix Automaton']:.2f} ms",
    )

    chart_rows = [
        {
            "algorithm": algorithm,
            "estimated_ms": elapsed,
        }
        for algorithm, elapsed in estimates.items()
    ]

    st.bar_chart(
        chart_rows,
        x="algorithm",
        y="estimated_ms",
    )

    preferred = min(
        estimates,
        key=estimates.get,
    )

    st.success(
        f"Lowest Estimated Execution Time: {preferred}"
    )

    st.caption(
        "Estimates include one index construction and "
        "assume a fixed catalogue with a similar query "
        "distribution. These are projections, not new "
        "benchmark measurements."
    )


# ==================================================
# Main Dashboard
# ==================================================


def render_suffix_dashboard() -> None:

    st.header("Marketplace Text Search")

    st.caption(
        "Suffix Arrays, Longest Common Prefixes "
        "and Suffix Automata"
    )

    size = st.selectbox(
        "Text Search Catalogue Size",
        [20, 1000],
        index=1,
        key="text_catalogue_size",
    )

    path = DATA_DIR / f"products_{size}.csv"

    if not path.exists():

        st.error(
            f"Catalogue file not found: {path.name}"
        )

        return

    file_path = str(path)

    modified_ns = path.stat().st_mtime_ns

    products, descriptions = get_catalogue(
        file_path,
        modified_ns,
    )

    (
        search_tab,
        suffix_tab,
        automaton_tab,
        performance_tab,
        comparison_tab,
    ) = st.tabs([
        "Substring Search",
        "Suffix Array & LCP",
        "Suffix Automaton",
        "Performance",
        "Algorithm Comparison",
    ])

    with search_tab:

        render_substring_search(
            products,
            descriptions,
            file_path,
            modified_ns,
        )

    with suffix_tab:

        render_suffix_analysis()

    with automaton_tab:

        render_automaton_analysis()

    with performance_tab:

        render_suffix_benchmark()

    with comparison_tab:

        render_automaton_benchmark()

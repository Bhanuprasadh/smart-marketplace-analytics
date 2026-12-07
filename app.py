
import csv
import time
from pathlib import Path

import streamlit as st

from algorithms import (
    Product,
    load_products,
    linear_search,
    build_category_index,
    indexed_search,
)

from range_dashboard import render_range_dashboard
from persistence_dashboard import render_persistence_dashboard
from suffix_dashboard import render_suffix_dashboard

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Smart Marketplace",
    page_icon="🛒",
    layout="wide",
)

st.title("Smart Marketplace")
st.caption(
    "Search & Analytics | Module 1 — Algorithm Engineering"
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


# ============================================================
# REUSABLE FUNCTIONS
# ============================================================

@st.cache_data
def get_catalogue(
    file_path: str,
    modified_ns: int,
) -> tuple[list[Product], dict[str, list[Product]]]:

    products = load_products(file_path)

    index = build_category_index(products)

    return products, index


def load_experiment(
    filename: str,
    integer_fields: set[str],
    boolean_fields: set[str] | None = None,
) -> list[dict[str, int | float | bool]]:

    file_path = RESULTS_DIR / filename

    if not file_path.exists():
        return []

    boolean_fields = boolean_fields or set()

    rows: list[dict[str, int | float | bool]] = []

    with file_path.open(newline="") as file:

        for row in csv.DictReader(file):

            converted: dict[str, int | float | bool] = {}

            for key, value in row.items():

                if key in boolean_fields:
                    converted[key] = value.lower() == "true"

                elif key in integer_fields:
                    converted[key] = int(value)

                else:
                    converted[key] = float(value)

            rows.append(converted)

    return rows


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("Search Filters")

size = st.sidebar.selectbox(
    "Catalogue Size",
    [20, 1000],
    index=1,
)

catalogue_path = DATA_DIR / f"products_{size}.csv"

if not catalogue_path.exists():

    st.error(
        "Catalogue not found. "
        "Run generate_data.py first."
    )

    st.stop()


products, category_index = get_catalogue(
    str(catalogue_path),
    catalogue_path.stat().st_mtime_ns,
)


if not products:

    st.warning("The selected catalogue is empty.")

    st.stop()


category = st.sidebar.selectbox(
    "Category",
    sorted(category_index.keys()),
)


max_price = st.sidebar.slider(
    "Maximum Price (₹)",
    min_value=10000,
    max_value=100000,
    value=60000,
    step=5000,
)


search_algorithm = st.sidebar.selectbox(
    "Search Algorithm",
    [
        "Indexed Search",
        "Linear Search",
    ],
)


st.sidebar.divider()

st.sidebar.header("Project Information")

st.sidebar.write("Module 1")
st.sidebar.caption(
    "Algorithm Engineering & Hardware-Aware Analysis"
)

st.sidebar.write("Storage: CSV")
st.sidebar.write("Execution: Local CPU")
st.sidebar.write("Language: Python")


# ============================================================
# SEARCH ENGINE
# ============================================================

start = time.perf_counter_ns()

if search_algorithm == "Indexed Search":

    results, operations = indexed_search(
        category_index,
        max_price,
        category,
    )

else:

    results, operations = linear_search(
        products,
        max_price,
        category,
    )

elapsed_ms = (
    time.perf_counter_ns() - start
) / 1_000_000


operation_reduction = (
    1 - operations / len(products)
) * 100


# ============================================================
# DASHBOARD METRICS
# ============================================================

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Total Products",
    f"{len(products):,}",
)

col2.metric(
    "Matching Products",
    f"{len(results):,}",
)

col3.metric(
    "Search Time",
    f"{elapsed_ms:.4f} ms",
)

col4.metric(
    "Records Examined",
    f"{operations:,}",
)

col5.metric(
    "Operation Reduction",
    f"{operation_reduction:.2f}%",
)

st.caption(
    "Search latency excludes catalogue loading "
    "and index construction."
)


# ============================================================
# DASHBOARD NAVIGATION
# ============================================================

(
    marketplace_tab,
    hardware_tab,
    amortized_tab,
    fingerprint_tab,
    optimization_tab,
    batch_tab,
    range_tab,
    persistence_tab,
    suffix_tab,
) = st.tabs(
    [
        "Marketplace",
        "Hardware",
        "Amortised Analysis",
        "Fingerprints",
        "Optimisation",
        "Batch Performance",
        "Range Analytics",
        "Catalogue Versions",
        "Substring Search",
    ]
)


# ============================================================
# SESSION 1 — MARKETPLACE SEARCH
# ============================================================

with marketplace_tab:

    st.subheader("Product Search Results")

    if results:

        st.dataframe(
            results,
            width="stretch",
            hide_index=True,
        )

    else:

        st.info(
            "No products match the selected filters."
        )

    st.divider()

    st.subheader("Catalogue Analytics")

    left, right = st.columns(2)

    with left:

        st.markdown("#### Products by Category")

        category_counts = [
            {
                "category": name,
                "products": len(items),
            }
            for name, items in category_index.items()
        ]

        st.bar_chart(
            category_counts,
            x="category",
            y="products",
        )

    with right:

        st.markdown("#### Inventory Summary")

        in_stock = sum(
            product["stock"] > 0
            for product in products
        )

        total_stock = sum(
            product["stock"]
            for product in products
        )

        st.metric(
            "In-stock Listings",
            in_stock,
        )

        st.metric(
            "Out-of-stock Listings",
            len(products) - in_stock,
        )

        st.metric(
            "Total Inventory Units",
            f"{total_stock:,}",
        )

    st.divider()

    with st.expander(
        "Algorithm Engineering Details",
        expanded=True,
    ):

        st.write(
            "Selected Algorithm:",
            search_algorithm,
        )

        if search_algorithm == "Indexed Search":

            st.write(
                "Expected Query Complexity: O(1 + k)"
            )

            st.write(
                "Worst-case Query Complexity: O(n)"
            )

            st.write(
                "Index Construction: Expected O(n)"
            )

            st.write(
                "Index Storage: O(n)"
            )

            st.caption(
                "k represents the number of products "
                "in the selected category."
            )

        else:

            st.write(
                "Time Complexity: O(n)"
            )

            st.write(
                "Auxiliary Space: O(1), "
                "excluding results"
            )

        st.write(
            "Records Examined:",
            operations,
        )

        st.write(
            "Matching Products:",
            len(results),
        )

        st.write(
            "Computational Model: RAM"
        )

        st.write(
            "Operation Reduction:",
            f"{operation_reduction:.2f}%",
        )


# ============================================================
# SESSION 2 — HARDWARE-AWARE ANALYSIS
# ============================================================

with hardware_tab:

    st.header("Hardware Performance Experiment")

    benchmark_results = load_experiment(
        "hardware_benchmark.csv",
        integer_fields={"size"},
    )

    if benchmark_results:

        largest = benchmark_results[-1]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Largest Dataset",
            f"{largest['size']:,}",
        )

        col2.metric(
            "Sequential Access",
            f"{largest['sequential_ms']:.4f} ms",
        )

        col3.metric(
            "Indirect / Sequential Ratio",
            f"{largest['ratio']:.2f}x",
        )

        st.dataframe(
            benchmark_results,
            width="stretch",
            hide_index=True,
        )

        st.markdown(
            "#### Sequential vs Indirect Access"
        )

        st.line_chart(
            benchmark_results,
            x="size",
            y=[
                "sequential_ms",
                "indirect_ms",
            ],
        )

        st.markdown("#### Access Time Ratio")

        st.bar_chart(
            benchmark_results,
            x="size",
            y="ratio",
        )

        st.caption(
            "Both access patterns have O(n) complexity. "
            "Observed differences include memory locality "
            "and Python runtime overhead."
        )

    else:

        st.info(
            "Run 'uv run python benchmark.py' "
            "to generate hardware benchmark results."
        )


# ============================================================
# SESSION 3 — AMORTISED ANALYSIS
# ============================================================

with amortized_tab:

    st.header("Amortised Analysis — Dynamic Buffer")

    amortized_results = load_experiment(
        "amortized.csv",
        integer_fields={
            "append",
            "size",
            "capacity",
            "copies",
            "total_copies",
            "actual_cost",
        },
    )

    if amortized_results:

        final = amortized_results[-1]

        total_cost = sum(
            row["actual_cost"]
            for row in amortized_results
        )

        average_cost = (
            total_cost / len(amortized_results)
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Appends",
            len(amortized_results),
        )

        col2.metric(
            "Final Capacity",
            final["capacity"],
        )

        col3.metric(
            "Total Copies",
            final["total_copies"],
        )

        col4.metric(
            "Average Operation Cost",
            f"{average_cost:.4f}",
        )

        st.dataframe(
            amortized_results,
            width="stretch",
            hide_index=True,
        )

        st.markdown("#### Buffer Growth")

        st.line_chart(
            amortized_results,
            x="append",
            y=[
                "size",
                "capacity",
            ],
        )

        st.markdown("#### Resize Copy Operations")

        st.bar_chart(
            amortized_results,
            x="append",
            y="copies",
        )

        st.markdown("#### Actual Cost per Append")

        st.bar_chart(
            amortized_results,
            x="append",
            y="actual_cost",
        )

        st.caption(
            "Capacity doubling provides amortised O(1) "
            "append complexity, despite occasional O(n) "
            "resize operations."
        )

    else:

        st.info(
            "Run 'uv run python amortized.py' "
            "to generate buffer results."
        )


# ============================================================
# SESSION 4 — EXPECTED COMPLEXITY AND FINGERPRINTS
# ============================================================

with fingerprint_tab:

    st.header("Expected Complexity — Fingerprints")

    fingerprint_results = load_experiment(
        "fingerprints.csv",
        integer_fields={
            "size",
            "bits",
            "duplicates",
            "collisions",
            "naive_comparisons",
            "hash_comparisons",
        },
    )

    if fingerprint_results:

        available_sizes = sorted(
            {
                int(row["size"])
                for row in fingerprint_results
            }
        )

        selected_size = st.selectbox(
            "Fingerprint Experiment Dataset Size",
            available_sizes,
            index=len(available_sizes) - 1,
        )

        selected_results = [
            row
            for row in fingerprint_results
            if row["size"] == selected_size
        ]

        best = max(
            selected_results,
            key=lambda row: row["speedup"],
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Duplicate Pairs",
            f"{best['duplicates']:,}",
        )

        col2.metric(
            "Maximum Observed Speedup",
            f"{best['speedup']:.2f}x",
        )

        col3.metric(
            "Fastest Fingerprint Width",
            f"{best['bits']} bits",
        )

        st.dataframe(
            selected_results,
            width="stretch",
            hide_index=True,
        )

        st.markdown(
            "#### Fingerprint Width vs Collisions"
        )

        st.bar_chart(
            selected_results,
            x="bits",
            y="collisions",
        )

        st.markdown(
            "#### Execution Time Comparison"
        )

        st.line_chart(
            selected_results,
            x="bits",
            y=[
                "naive_ms",
                "hash_ms",
            ],
        )

        st.markdown(
            "#### String Comparison Count"
        )

        st.bar_chart(
            selected_results,
            x="bits",
            y=[
                "naive_comparisons",
                "hash_comparisons",
            ],
        )

        st.markdown("#### Algorithm Speedup")

        st.bar_chart(
            selected_results,
            x="bits",
            y="speedup",
        )

        st.caption(
            "Exact string verification prevents false "
            "duplicate matches caused by hash collisions."
        )

    else:

        st.info(
            "Run 'uv run python fingerprints.py' "
            "to generate fingerprint results."
        )


# ============================================================
# SESSION 5 — PROFILING-DRIVEN OPTIMISATION
# ============================================================

with optimization_tab:

    st.header("Profiling-Driven Search Optimisation")

    optimization_results = load_experiment(
        "optimization.csv",
        integer_fields={
            "size",
            "matches",
            "baseline_operations",
            "optimized_operations",
            "break_even_queries",
        },
    )

    if optimization_results:

        largest = optimization_results[-1]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Catalogue Size",
            f"{largest['size']:,}",
        )

        col2.metric(
            "Search Speedup",
            f"{largest['speedup']:.2f}x",
        )

        col3.metric(
            "Operation Reduction",
            f"{largest['operation_reduction']:.2f}%",
        )

        col4.metric(
            "Break-even Queries",
            int(largest["break_even_queries"])
            if largest["break_even_queries"] >= 0
            else "N/A",
        )

        st.dataframe(
            optimization_results,
            width="stretch",
            hide_index=True,
        )

        st.markdown(
            "#### Search Latency Comparison"
        )

        st.line_chart(
            optimization_results,
            x="size",
            y=[
                "baseline_ms",
                "optimized_ms",
            ],
        )

        st.markdown(
            "#### Operation Count Comparison"
        )

        st.bar_chart(
            optimization_results,
            x="size",
            y=[
                "baseline_operations",
                "optimized_operations",
            ],
        )

        st.markdown(
            "#### Index Construction Cost"
        )

        st.line_chart(
            optimization_results,
            x="size",
            y="index_build_ms",
        )

        st.markdown("#### Search Speedup")

        st.bar_chart(
            optimization_results,
            x="size",
            y="speedup",
        )

        st.caption(
            "Category indexing reduces unnecessary "
            "product traversal at the cost of additional "
            "memory and preprocessing."
        )

    else:

        st.info(
            "Run 'uv run python optimization.py' "
            "to generate optimisation results."
        )


# ============================================================
# SESSION 6 — BATCH SEARCH PERFORMANCE
# ============================================================

with batch_tab:

    st.header("Batch Search Performance")

    batch_results = load_experiment(
        "batch_benchmark.csv",
        integer_fields={
            "size",
            "batch_size",
            "baseline_operations",
            "optimized_operations",
        },
        boolean_fields={"correctness"},
    )

    if batch_results:

        available_batches = sorted(
            {
                int(row["batch_size"])
                for row in batch_results
            }
        )

        selected_batch = st.selectbox(
            "Number of Search Requests",
            available_batches,
            index=len(available_batches) - 1,
        )

        filtered_results = [
            row
            for row in batch_results
            if row["batch_size"] == selected_batch
        ]

        largest = max(
            filtered_results,
            key=lambda row: row["size"],
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Catalogue Size",
            f"{largest['size']:,}",
        )

        col2.metric(
            "Batch Speedup",
            f"{largest['speedup']:.2f}x",
        )

        col3.metric(
            "Indexed Throughput",
            f"{largest['optimized_qps']:,.2f} QPS",
        )

        col4.metric(
            "End-to-End Speedup",
            f"{largest['end_to_end_speedup']:.2f}x",
        )

        st.dataframe(
            filtered_results,
            width="stretch",
            hide_index=True,
        )

        st.markdown(
            "#### Median Query Latency (P50)"
        )

        st.line_chart(
            filtered_results,
            x="size",
            y=[
                "baseline_p50_ms",
                "optimized_p50_ms",
            ],
        )

        st.markdown(
            "#### Tail Query Latency (P95)"
        )

        st.line_chart(
            filtered_results,
            x="size",
            y=[
                "baseline_p95_ms",
                "optimized_p95_ms",
            ],
        )

        st.markdown("#### Query Throughput")

        st.bar_chart(
            filtered_results,
            x="size",
            y=[
                "baseline_qps",
                "optimized_qps",
            ],
        )

        st.markdown(
            "#### Total Product Inspections"
        )

        st.bar_chart(
            filtered_results,
            x="size",
            y=[
                "baseline_operations",
                "optimized_operations",
            ],
        )

        st.markdown(
            "#### End-to-End Performance"
        )

        st.bar_chart(
            filtered_results,
            x="size",
            y=[
                "speedup",
                "end_to_end_speedup",
            ],
        )

        if all(
            row["correctness"]
            for row in batch_results
        ):

            st.success(
                "All recorded batch workloads passed "
                "correctness verification."
            )

        else:

            st.error(
                "One or more recorded workloads failed "
                "correctness verification."
            )

        st.caption(
            "Throughput represents sequential in-process "
            "search requests, not concurrent HTTP traffic."
        )

    else:

        st.info(
            "Run 'uv run python batch_benchmark.py' "
            "to generate batch performance results."
        )
with range_tab:
    render_range_dashboard()
    
with persistence_tab:
    render_persistence_dashboard()
    
with suffix_tab:
    render_suffix_dashboard()  #------------------------------------------------------------------------------

# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Smart Marketplace Search and Real-Time Analytics System "
    "| Module 1 | Python · Streamlit · Algorithm Engineering"
)

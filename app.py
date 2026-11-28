
import csv
import time
from pathlib import Path

import streamlit as st

from algorithms import load_products, linear_search


# Page configuration
st.set_page_config(
    page_title="Smart Marketplace",
    page_icon="🛒",
    layout="wide",
)

st.title("Smart Marketplace")
st.caption("Search & Analytics | Module 1")


# Load products
@st.cache_data
def get_products(size: int):
    return load_products(f"data/products_{size}.csv")


# Sidebar filters
st.sidebar.header("Search Filters")

size = st.sidebar.selectbox(
    "Catalogue Size",
    [20, 1000],
    index=1,
)

products = get_products(size)

category = st.sidebar.selectbox(
    "Category",
    sorted({p["category"] for p in products}),
)

max_price = st.sidebar.slider(
    "Maximum Price (₹)",
    min_value=10000,
    max_value=100000,
    value=60000,
    step=5000,
)


# Linear search
start = time.perf_counter()

results, operations = linear_search(
    products, max_price, category
)

elapsed_ms = (time.perf_counter() - start) * 1000


# Dashboard metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Products", len(products))
col2.metric("Matching Products", len(results))
col3.metric("Search Time", f"{elapsed_ms:.4f} ms")
col4.metric("Operations", operations)


# Search results
st.subheader("Product Search Results")

st.dataframe(
    results,
    width="stretch",
    hide_index=True,
)


# Catalogue analytics
st.subheader("Catalogue Analytics")

left, right = st.columns(2)

with left:
    st.write("Products by Category")

    counts = {}

    for product in products:
        name = product["category"]
        counts[name] = counts.get(name, 0) + 1

    st.bar_chart(counts)

with right:
    st.write("Inventory Summary")

    in_stock = sum(p["stock"] > 0 for p in products)

    st.metric("In-stock Listings", in_stock)
    st.metric(
        "Out-of-stock Listings",
        len(products) - in_stock
    )


# Algorithm details
with st.expander("Algorithm Engineering Details"):
    st.write("Algorithm: Linear Search")
    st.write("Time Complexity: O(n)")
    st.write("Auxiliary Space: O(1), excluding results")
    st.write(f"Records Examined: {operations}")
    st.write("Computational Model: RAM")


# Hardware benchmark
st.divider()
st.subheader("Hardware Performance Experiment")

benchmark_file = Path("results/hardware_benchmark.csv")

if benchmark_file.exists():

    with open(benchmark_file, newline="") as file:
        benchmark_results = list(csv.DictReader(file))

    for row in benchmark_results:
        row["size"] = int(row["size"])
        row["sequential_ms"] = float(row["sequential_ms"])
        row["indirect_ms"] = float(row["indirect_ms"])
        row["ratio"] = float(row["ratio"])

    st.dataframe(
        benchmark_results,
        width="stretch",
        hide_index=True,
    )

    st.line_chart(
        benchmark_results,
        x="size",
        y=["sequential_ms", "indirect_ms"],
    )

    st.caption(
        "Lower execution time is better. "
        "Results are measured locally using Python."
    )

else:
    st.info(
        "Run 'uv run python benchmark.py' "
        "to generate performance results."
    )




st.divider()
st.subheader("Amortised Analysis — Dynamic Buffer")

amortized_file = Path("results/amortized.csv")

if amortized_file.exists():
    with open(amortized_file, newline="") as f:
        amortized_results = list(csv.DictReader(f))

    for row in amortized_results:
        for key in row:
            row[key] = int(row[key])

    st.dataframe(
        amortized_results,
        width="stretch",
        hide_index=True,
    )

    st.line_chart(
        amortized_results,
        x="append",
        y=["size", "capacity"],
    )

    st.bar_chart(
        amortized_results,
        x="append",
        y="copies",
    )
else:
    st.info("Run amortized.py to generate buffer results.")


st.divider()
st.subheader("Expected Complexity — Fingerprints")

fingerprint_file = Path("results/fingerprints.csv")

if fingerprint_file.exists():

    with fingerprint_file.open(newline="") as file:
        fingerprint_results = [
            {
                key: float(value)
                if key in ["naive_ms", "hash_ms", "speedup"]
                else int(value)
                for key, value in row.items()
            }
            for row in csv.DictReader(file)
        ]

    selected_size = st.selectbox(
        "Fingerprint experiment dataset size",
        [20, 1000, 5000],
        index=2,
    )

    selected_results = [
        row
        for row in fingerprint_results
        if row["size"] == selected_size
    ]

    st.dataframe(
        selected_results,
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### Fingerprint Width vs Collisions")

    st.bar_chart(
        selected_results,
        x="bits",
        y="collisions",
    )

    st.markdown("#### Execution Time Comparison")

    st.line_chart(
        selected_results,
        x="bits",
        y=["naive_ms", "hash_ms"],
    )

    st.markdown("#### Algorithm Speedup")

    st.bar_chart(
        selected_results,
        x="bits",
        y="speedup",
    )

else:
    st.info(
        "Run fingerprints.py to generate experiment results."
    )



st.divider()
st.subheader("Profiling-Driven Search Optimisation")

optimization_file = Path("results/optimization.csv")

if optimization_file.exists():

    with optimization_file.open(newline="") as file:

        optimization_results = [
            {
                key: float(value)
                if key in [
                    "baseline_ms",
                    "optimized_ms",
                    "index_build_ms",
                    "speedup",
                    "operation_reduction",
                ]
                else int(value)
                for key, value in row.items()
            }
            for row in csv.DictReader(file)
        ]

    selected = optimization_results[-1]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Catalogue Size",
        f"{selected['size']:,}",
    )

    col2.metric(
        "Search Speedup",
        f"{selected['speedup']}x",
    )

    col3.metric(
        "Operation Reduction",
        f"{selected['operation_reduction']}%",
    )

    col4.metric(
        "Break-even Queries",
        selected["break_even_queries"]
        if selected["break_even_queries"] >= 0
        else "N/A",
    )

    st.dataframe(
        optimization_results,
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### Search Latency Comparison")

    st.line_chart(
        optimization_results,
        x="size",
        y=["baseline_ms", "optimized_ms"],
    )

    st.markdown("#### Operation Count Comparison")

    st.bar_chart(
        optimization_results,
        x="size",
        y=[
            "baseline_operations",
            "optimized_operations",
        ],
    )

    st.markdown("#### Index Construction Cost")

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

else:

    st.info(
        "Run optimization.py to generate benchmark results."
    )

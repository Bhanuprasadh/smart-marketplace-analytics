
import csv
from pathlib import Path

import streamlit as st

from range_structures import (
    FenwickTree,
    LazySegmentTree,
)


def render_range_dashboard() -> None:

    st.header("Range Queries & Inventory Analytics")

    initial = [
        10, 20, 15, 30,
        25, 40, 35, 50,
    ]

    if "daily_sales" not in st.session_state:
        st.session_state.daily_sales = initial.copy()

    if "inventory" not in st.session_state:
        st.session_state.inventory = initial.copy()

    sales_tab, inventory_tab, benchmark_tab = st.tabs(
        [
            "Daily Sales",
            "Inventory Updates",
            "Performance",
        ]
    )

    # Fenwick Tree
    with sales_tab:

        st.subheader("Fenwick Tree — Daily Sales")

        sales = st.session_state.daily_sales

        day = st.number_input(
            "Day",
            min_value=1,
            max_value=len(sales),
            value=1,
        )

        units = st.number_input(
            "Additional Sales",
            min_value=0,
            value=5,
        )

        if st.button("Record Sales"):

            sales[day - 1] += units

            st.success("Sales updated.")

        tree = FenwickTree(sales)

        left, right = st.slider(
            "Sales Period",
            min_value=1,
            max_value=len(sales),
            value=(1, len(sales)),
        )

        total = tree.range_sum(
            left - 1,
            right - 1,
        )

        expected = sum(
            sales[left - 1:right]
        )

        col1, col2 = st.columns(2)

        col1.metric("Selected Period Sales", total)
        col2.metric("Total Sales", sum(sales))

        st.bar_chart(
            [
                {"day": i + 1, "sales": value}
                for i, value in enumerate(sales)
            ],
            x="day",
            y="sales",
        )

        if total == expected:
            st.success("Naive oracle verification passed.")

        st.caption(
            "Fenwick tree: O(log n) point updates "
            "and range queries."
        )

    # Lazy Segment Tree
    with inventory_tab:

        st.subheader("Lazy Segment Tree — Bulk Inventory")

        inventory = st.session_state.inventory

        left, right = st.slider(
            "Product Position Range",
            min_value=1,
            max_value=len(inventory),
            value=(1, 4),
        )

        delta = st.number_input(
            "Stock Adjustment",
            min_value=-100,
            max_value=100,
            value=10,
        )

        tree = LazySegmentTree(inventory)

        if st.button("Apply Inventory Adjustment"):

            if any(
                inventory[i] + delta < 0
                for i in range(left - 1, right)
            ):

                st.error(
                    "Adjustment would create negative stock."
                )

            else:

                tree.range_add(
                    left - 1,
                    right - 1,
                    delta,
                )

                for i in range(left - 1, right):
                    inventory[i] += delta

                st.success("Inventory updated.")

        total = tree.range_sum(
            left - 1,
            right - 1,
        )

        col1, col2 = st.columns(2)

        col1.metric("Selected Range Stock", total)
        col2.metric("Total Inventory", sum(inventory))

        st.bar_chart(
            [
                {"product": i + 1, "stock": value}
                for i, value in enumerate(inventory)
            ],
            x="product",
            y="stock",
        )

        if total == sum(inventory[left - 1:right]):
            st.success("Naive oracle verification passed.")

        st.caption(
            "Lazy segment tree: O(log n) range "
            "additions and range queries."
        )

    # Benchmark Results
    with benchmark_tab:

        st.subheader("Range Structure Performance")

        path = (
            Path(__file__).resolve().parent
            / "results"
            / "range_benchmark.csv"
        )

        if not path.exists():

            st.info("Run range_benchmark.py first.")
            return

        with path.open(newline="") as file:

            rows = [
                {
                    key: (
                        value
                        if key == "algorithm"
                        else value.lower() == "true"
                        if key == "correctness"
                        else int(value)
                        if key in {"size", "operations"}
                        else float(value)
                    )
                    for key, value in row.items()
                }
                for row in csv.DictReader(file)
            ]

        algorithm = st.selectbox(
            "Select Data Structure",
            [
                "Fenwick Tree",
                "Lazy Segment Tree",
            ],
        )

        selected = [
            row for row in rows
            if row["algorithm"] == algorithm
        ]

        if not selected:
            st.info("No benchmark results available.")
            return

        best = max(
            selected,
            key=lambda row: float(row["speedup"]),
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Maximum Speedup",
            f"{best['speedup']}x",
        )

        col2.metric(
            "Largest Dataset",
            f"{max(int(r['size']) for r in selected):,}",
        )

        col3.metric(
            "Verified Workloads",
            sum(bool(r["correctness"]) for r in selected),
        )

        st.dataframe(
            selected,
            width="stretch",
            hide_index=True,
        )

        st.markdown("#### Execution Time")

        st.line_chart(
            selected,
            x="size",
            y=["baseline_ms", "optimized_ms"],
        )

        st.markdown("#### Construction Cost")

        st.line_chart(
            selected,
            x="size",
            y="build_ms",
        )

        st.markdown("#### Speedup Comparison")

        st.bar_chart(
            selected,
            x="size",
            y=["speedup", "end_to_end_speedup"],
        )

        if all(row["correctness"] for row in selected):
            st.success("All selected workloads passed.")

    if st.button("Reset Range Analytics"):

        st.session_state.daily_sales = initial.copy()
        st.session_state.inventory = initial.copy()

        st.rerun()

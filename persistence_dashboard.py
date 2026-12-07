
import csv
from pathlib import Path

import streamlit as st

from persistent_tree import PersistentSegmentTree


def render_persistence_dashboard() -> None:

    st.header("Persistent Catalogue Snapshots")

    initial = [10, 20, 30, 40, 50, 60, 70, 80]

    if "persistent_inventory" not in st.session_state:

        st.session_state.persistent_inventory = (
            PersistentSegmentTree(initial)
        )

        st.session_state.version_history = [
            {
                "version": 0,
                "parent": "-",
                "product": "-",
                "adjustment": 0,
            }
        ]

    tree = st.session_state.persistent_inventory

    snapshot_tab, history_tab, benchmark_tab = st.tabs(
        [
            "Version Management",
            "Historical Queries",
            "Performance",
        ]
    )

    with snapshot_tab:

        st.subheader("Create Inventory Version")

        parent = st.selectbox(
            "Parent Version",
            list(range(tree.version_count)),
            format_func=lambda v: f"V{v}",
            key="persistent_parent",
        )

        product = st.number_input(
            "Product Position",
            min_value=1,
            max_value=tree.n,
            value=1,
        )

        delta = st.number_input(
            "Inventory Adjustment",
            min_value=-100,
            max_value=100,
            value=5,
        )

        current_stock = tree.range_sum(
            parent,
            product - 1,
            product - 1,
        )

        st.metric("Current Product Stock", current_stock)

        if st.button("Create New Version"):

            if current_stock + delta < 0:

                st.error(
                    "Adjustment would create negative stock."
                )

            else:

                version = tree.update(
                    parent,
                    product - 1,
                    delta,
                )

                st.session_state.version_history.append(
                    {
                        "version": version,
                        "parent": parent,
                        "product": product,
                        "adjustment": delta,
                    }
                )

                st.success(
                    f"Version V{version} created from V{parent}."
                )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Versions",
            tree.version_count,
        )

        col2.metric(
            "Allocated Tree Nodes",
            tree.node_count,
        )

        col3.metric(
            "Latest Inventory",
            tree.range_sum(
                tree.version_count - 1,
                0,
                tree.n - 1,
            ),
        )

        st.dataframe(
            st.session_state.version_history,
            width="stretch",
            hide_index=True,
        )

    with history_tab:

        st.subheader("Historical Inventory Queries")

        version = st.selectbox(
            "Select Historical Version",
            list(range(tree.version_count)),
            format_func=lambda v: f"V{v}",
            key="persistent_query_version",
        )

        left, right = st.slider(
            "Product Range",
            min_value=1,
            max_value=tree.n,
            value=(1, tree.n),
            key="persistent_query_range",
        )

        historical_total = tree.range_sum(
            version,
            left - 1,
            right - 1,
        )

        initial_total = tree.range_sum(
            0,
            left - 1,
            right - 1,
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Historical Range Stock",
            historical_total,
        )

        col2.metric(
            "Change from V0",
            historical_total - initial_total,
        )

        inventory = [
            {
                "product": i + 1,
                "initial_stock": tree.range_sum(0, i, i),
                "historical_stock": tree.range_sum(
                    version, i, i
                ),
            }
            for i in range(tree.n)
        ]

        st.bar_chart(
            inventory,
            x="product",
            y=["initial_stock", "historical_stock"],
        )

        st.dataframe(
            inventory,
            width="stretch",
            hide_index=True,
        )

        st.caption(
            "Historical versions remain unchanged "
            "when new versions are created."
        )

    with benchmark_tab:

        st.subheader("Persistence Benchmark")

        path = (
            Path(__file__).resolve().parent
            / "results"
            / "persistence_benchmark.csv"
        )

        if not path.exists():

            st.info("Run persistence_benchmark.py first.")

        else:

            integer_fields = {
                "size",
                "updates",
                "versions",
                "queries",
                "snapshot_slots",
                "persistent_nodes",
            }

            with path.open(newline="") as file:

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

            if rows:

                size = st.selectbox(
                    "Catalogue Size",
                    sorted({r["size"] for r in rows}),
                    index=len({r["size"] for r in rows}) - 1,
                )

                selected = [
                    r for r in rows
                    if r["size"] == size
                ]

                best = max(
                    selected,
                    key=lambda r: r["memory_reduction_pct"],
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Memory Reduction",
                    f"{best['memory_reduction_pct']}%",
                )

                col2.metric(
                    "Execution Speedup",
                    f"{best['speedup']}x",
                )

                col3.metric(
                    "Versions",
                    f"{best['versions']:,}",
                )

                st.dataframe(
                    selected,
                    width="stretch",
                    hide_index=True,
                )

                st.markdown("#### Memory Consumption (KiB)")

                st.line_chart(
                    selected,
                    x="updates",
                    y=[
                        "baseline_memory_kib",
                        "optimized_memory_kib",
                    ],
                )

                st.markdown("#### Execution Time (ms)")

                st.line_chart(
                    selected,
                    x="updates",
                    y=["baseline_ms", "optimized_ms"],
                )

                st.markdown("#### Memory Reduction (%)")

                st.bar_chart(
                    selected,
                    x="updates",
                    y="memory_reduction_pct",
                )

                if all(r["correctness"] for r in selected):

                    st.success(
                        "All selected workloads passed."
                    )

    if st.button("Reset Catalogue Versions"):

        del st.session_state.persistent_inventory
        del st.session_state.version_history

        st.session_state.pop("persistent_parent", None)
        st.session_state.pop("persistent_query_version", None)

        st.rerun()

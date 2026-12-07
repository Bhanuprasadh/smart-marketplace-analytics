
import csv
import gc
import random
import statistics
import time
import tracemalloc

from pathlib import Path

from persistent_tree import PersistentSegmentTree


def full_copy(values, updates, queries):

    snapshots = [values.copy()]

    for parent, index, delta in updates:

        snapshot = snapshots[parent].copy()

        snapshot[index] += delta

        snapshots.append(snapshot)

    results = [
        sum(snapshots[v][left:right + 1])
        for v, left, right in queries
    ]

    return results, snapshots


def persistent(values, updates, queries):

    tree = PersistentSegmentTree(values)

    for parent, index, delta in updates:

        tree.update(parent, index, delta)

    results = [
        tree.range_sum(v, left, right)
        for v, left, right in queries
    ]

    return results, tree


def measure_time(function, *args):

    start = time.perf_counter_ns()

    result = function(*args)

    elapsed = (
        time.perf_counter_ns() - start
    ) / 1_000_000

    return result, elapsed


def measure_memory(function, *args):

    gc.collect()

    tracemalloc.start()

    try:

        result = function(*args)

        current, peak = tracemalloc.get_traced_memory()

        return current, peak

    finally:

        tracemalloc.stop()


def run_experiment():

    sizes = [100, 1000, 10000]

    update_counts = [100, 500, 1000]

    rows = []

    for size in sizes:

        for count in update_counts:

            rng = random.Random(42)

            values = [
                rng.randint(0, 100)
                for _ in range(size)
            ]

            updates = [
                (
                    rng.randrange(i + 1),
                    rng.randrange(size),
                    rng.randint(-10, 10),
                )
                for i in range(count)
            ]

            queries = []

            for _ in range(500):

                left = rng.randrange(size)

                right = rng.randrange(left, size)

                version = rng.randrange(count + 1)

                queries.append(
                    (version, left, right)
                )

            args = (values, updates, queries)

            baseline_times = []
            optimized_times = []

            node_count = 0

            for trial in range(3):

                if trial % 2 == 0:

                    baseline, b_ms = measure_time(
                        full_copy, *args
                    )

                    optimized, o_ms = measure_time(
                        persistent, *args
                    )

                else:

                    optimized, o_ms = measure_time(
                        persistent, *args
                    )

                    baseline, b_ms = measure_time(
                        full_copy, *args
                    )

                assert baseline[0] == optimized[0]

                node_count = optimized[1].node_count

                baseline_times.append(b_ms)
                optimized_times.append(o_ms)

                del baseline, optimized

            b_current, b_peak = measure_memory(
                full_copy, *args
            )

            o_current, o_peak = measure_memory(
                persistent, *args
            )

            b_ms = statistics.median(baseline_times)
            o_ms = statistics.median(optimized_times)

            row = {
                "size": size,
                "updates": count,
                "versions": count + 1,
                "queries": len(queries),
                "baseline_ms": round(b_ms, 6),
                "optimized_ms": round(o_ms, 6),
                "baseline_memory_kib": round(
                    b_current / 1024, 3
                ),
                "optimized_memory_kib": round(
                    o_current / 1024, 3
                ),
                "baseline_peak_kib": round(
                    b_peak / 1024, 3
                ),
                "optimized_peak_kib": round(
                    o_peak / 1024, 3
                ),
                "snapshot_slots": size * (count + 1),
                "persistent_nodes": node_count,
                "speedup": round(b_ms / o_ms, 2),
                "memory_reduction_pct": round(
                    (1 - o_current / b_current) * 100,
                    2,
                ),
                "correctness": True,
            }

            rows.append(row)

            print(row)

    output = Path(
        "results/persistence_benchmark.csv"
    )

    output.parent.mkdir(exist_ok=True)

    with output.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    run_experiment()

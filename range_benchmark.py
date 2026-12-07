
import csv
import random
import statistics
import time
from pathlib import Path

from range_structures import (
    FenwickTree,
    LazySegmentTree,
)


def generate_workload(
    size: int,
    count: int,
    range_updates: bool,
) -> list[tuple[str, int, int, int]]:

    rng = random.Random(42)

    operations = []

    for _ in range(count):

        left = rng.randrange(size)

        right = rng.randrange(left, size)

        if rng.random() < 0.5:

            if not range_updates:
                right = left

            operations.append(
                ("update", left, right, 5)
            )

        else:

            operations.append(
                ("query", left, right, 0)
            )

    return operations


def run_naive(values, operations):

    results = []

    for operation, left, right, delta in operations:

        if operation == "update":

            for i in range(left, right + 1):
                values[i] += delta

        else:

            results.append(
                sum(values[left:right + 1])
            )

    return results


def run_fenwick(tree, operations):

    results = []

    for operation, left, right, delta in operations:

        if operation == "update":

            tree.update(left, delta)

        else:

            results.append(
                tree.range_sum(left, right)
            )

    return results


def run_segment(tree, operations):

    results = []

    for operation, left, right, delta in operations:

        if operation == "update":

            tree.range_add(left, right, delta)

        else:

            results.append(
                tree.range_sum(left, right)
            )

    return results


def measure(function, state, operations):

    start = time.perf_counter_ns()

    results = function(state, operations)

    elapsed_ms = (
        time.perf_counter_ns() - start
    ) / 1_000_000

    return results, elapsed_ms


def run_experiment():

    sizes = [100, 1000, 10000, 100000]

    count = 1000

    trials = 3

    rows = []

    for size in sizes:

        rng = random.Random(42)

        values = [
            rng.randint(0, 100)
            for _ in range(size)
        ]

        configurations = [
            (
                "Fenwick Tree",
                FenwickTree,
                run_fenwick,
                False,
            ),
            (
                "Lazy Segment Tree",
                LazySegmentTree,
                run_segment,
                True,
            ),
        ]

        for name, constructor, runner, ranges in configurations:

            operations = generate_workload(
                size, count, ranges
            )

            baseline_times = []
            optimized_times = []
            build_times = []

            for trial in range(trials):

                baseline = values.copy()

                start = time.perf_counter_ns()

                tree = constructor(values)

                build_times.append(
                    (
                        time.perf_counter_ns() - start
                    ) / 1_000_000
                )

                if trial % 2 == 0:

                    expected, baseline_ms = measure(
                        run_naive,
                        baseline,
                        operations,
                    )

                    actual, optimized_ms = measure(
                        runner,
                        tree,
                        operations,
                    )

                else:

                    actual, optimized_ms = measure(
                        runner,
                        tree,
                        operations,
                    )

                    expected, baseline_ms = measure(
                        run_naive,
                        baseline,
                        operations,
                    )

                assert actual == expected

                assert tree.range_sum(
                    0, size - 1
                ) == sum(baseline)

                baseline_times.append(baseline_ms)
                optimized_times.append(optimized_ms)

            baseline_ms = statistics.median(
                baseline_times
            )

            optimized_ms = statistics.median(
                optimized_times
            )

            build_ms = statistics.median(
                build_times
            )

            row = {
                "algorithm": name,
                "size": size,
                "operations": count,
                "baseline_ms": round(baseline_ms, 6),
                "optimized_ms": round(optimized_ms, 6),
                "build_ms": round(build_ms, 6),
                "speedup": round(
                    baseline_ms / optimized_ms, 2
                ),
                "end_to_end_speedup": round(
                    baseline_ms / (
                        optimized_ms + build_ms
                    ),
                    2,
                ),
                "correctness": True,
            }

            rows.append(row)

            print(row)

    output = Path("results/range_benchmark.csv")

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

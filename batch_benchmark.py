
import csv
import math
import random
import statistics
import time
from pathlib import Path

from algorithms import (
    linear_search,
    build_category_index,
    indexed_search,
)

from optimization import generate_products


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0

    ordered = sorted(values)

    position = math.ceil(p * len(ordered)) - 1

    return ordered[max(0, position)]


def generate_queries(count: int) -> list[tuple[str, int]]:

    rng = random.Random(42)

    categories = [
        "Electronics/Laptops",
        "Electronics/Phones",
        "Electronics/Accessories",
        "Home/Furniture",
    ]

    return [
        (
            rng.choice(categories),
            rng.randint(10000, 100000),
        )
        for _ in range(count)
    ]


def measure_batch(search_function, queries):

    latencies = []
    operations = 0

    batch_start = time.perf_counter_ns()

    for category, max_price in queries:

        start = time.perf_counter_ns()

        results, count = search_function(
            max_price,
            category,
        )

        elapsed = time.perf_counter_ns() - start

        latencies.append(elapsed / 1_000_000)

        operations += count

    batch_ms = (
        time.perf_counter_ns() - batch_start
    ) / 1_000_000

    return latencies, operations, batch_ms


def run_experiment():

    sizes = [20, 1000, 10000, 100000]
    batch_sizes = [10, 100, 1000]
    trials = 3

    rows = []

    for size in sizes:

        products = generate_products(size)

        build_times = []

        for _ in range(5):

            start = time.perf_counter_ns()

            index = build_category_index(products)

            build_times.append(
                (time.perf_counter_ns() - start)
                / 1_000_000
            )

        index_build_ms = statistics.median(build_times)

        index = build_category_index(products)

        def baseline(max_price, category):
            return linear_search(
                products,
                max_price,
                category,
            )

        def optimized(max_price, category):
            return indexed_search(
                index,
                max_price,
                category,
            )

        for batch_size in batch_sizes:

            queries = generate_queries(batch_size)

            # Correctness verification
            for category, max_price in queries:

                expected, _ = baseline(
                    max_price,
                    category,
                )

                actual, _ = optimized(
                    max_price,
                    category,
                )

                assert actual == expected

            # Warm-up
            for category, max_price in queries[:5]:

                baseline(max_price, category)
                optimized(max_price, category)

            baseline_latencies = []
            optimized_latencies = []

            baseline_batches = []
            optimized_batches = []

            baseline_operations = 0
            optimized_operations = 0

            for trial in range(trials):

                # Alternate measurement order
                if trial % 2 == 0:
                    b = measure_batch(baseline, queries)
                    o = measure_batch(optimized, queries)
                else:
                    o = measure_batch(optimized, queries)
                    b = measure_batch(baseline, queries)

                baseline_latencies.extend(b[0])
                optimized_latencies.extend(o[0])

                baseline_operations = b[1]
                optimized_operations = o[1]

                baseline_batches.append(b[2])
                optimized_batches.append(o[2])

            baseline_batch_ms = statistics.median(
                baseline_batches
            )

            optimized_batch_ms = statistics.median(
                optimized_batches
            )

            indexed_total_ms = (
                index_build_ms + optimized_batch_ms
            )

            row = {
                "size": size,
                "batch_size": batch_size,

                "baseline_p50_ms": round(
                    statistics.median(baseline_latencies), 6
                ),

                "baseline_p95_ms": round(
                    percentile(baseline_latencies, 0.95), 6
                ),

                "optimized_p50_ms": round(
                    statistics.median(optimized_latencies), 6
                ),

                "optimized_p95_ms": round(
                    percentile(optimized_latencies, 0.95), 6
                ),

                "baseline_batch_ms": round(
                    baseline_batch_ms, 6
                ),

                "optimized_batch_ms": round(
                    optimized_batch_ms, 6
                ),

                "index_build_ms": round(
                    index_build_ms, 6
                ),

                "baseline_qps": round(
                    batch_size * 1000 / baseline_batch_ms, 2
                ),

                "optimized_qps": round(
                    batch_size * 1000 / optimized_batch_ms, 2
                ),

                "baseline_operations": baseline_operations,

                "optimized_operations": optimized_operations,

                "speedup": round(
                    baseline_batch_ms / optimized_batch_ms, 2
                ),

                "end_to_end_speedup": round(
                    baseline_batch_ms / indexed_total_ms, 2
                ),

                "correctness": True,
            }

            rows.append(row)

            print(row)

    Path("results").mkdir(exist_ok=True)

    output = Path("results/batch_benchmark.csv")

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

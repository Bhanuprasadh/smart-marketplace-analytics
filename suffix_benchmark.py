
import csv
import random
import statistics
import time
from pathlib import Path

from suffix_array import (
    SuffixArrayIndex,
    naive_substring_search,
)


def generate_descriptions(size: int):

    rng = random.Random(42)

    words = [
        "laptop",
        "wireless",
        "gaming",
        "portable",
        "keyboard",
        "monitor",
        "mouse",
        "premium",
        "storage",
        "battery",
        "lightweight",
        "charger",
    ]

    return {
        i: " ".join(rng.choices(words, k=8))
        for i in range(1, size + 1)
    }


def measure(search, queries):

    start = time.perf_counter_ns()

    results = [
        search(query)
        for query in queries
    ]

    elapsed = (
        time.perf_counter_ns() - start
    ) / 1_000_000

    return results, elapsed


def run_experiment():

    sizes = [20, 1000, 5000]

    patterns = [
        "laptop",
        "wire",
        "gaming",
        "battery",
        "portable",
        "lightweight",
        "gaming laptop",
        "xyz123",
        "monitor keyboard",
        "charger",
    ]

    rng = random.Random(42)

    queries = rng.choices(patterns, k=100)

    rows = []

    for size in sizes:

        descriptions = generate_descriptions(size)

        start = time.perf_counter_ns()

        index = SuffixArrayIndex(descriptions)

        build_ms = (
            time.perf_counter_ns() - start
        ) / 1_000_000

        def baseline(pattern):

            return naive_substring_search(
                descriptions, pattern
            )

        baseline_times = []
        indexed_times = []

        # Warm-up and correctness verification
        for query in patterns:

            assert baseline(query) == index.search(query)

        for trial in range(4):

            if trial % 2 == 0:

                expected, b_ms = measure(
                    baseline, queries
                )

                actual, i_ms = measure(
                    index.search, queries
                )

            else:

                actual, i_ms = measure(
                    index.search, queries
                )

                expected, b_ms = measure(
                    baseline, queries
                )

            assert actual == expected

            baseline_times.append(b_ms)
            indexed_times.append(i_ms)

        baseline_ms = statistics.median(
            baseline_times
        )

        indexed_ms = statistics.median(
            indexed_times
        )

        row = {
            "size": size,
            "text_length": len(index.text),
            "queries": len(queries),
            "suffix_count": len(index.sa),
            "max_lcp": max(index.lcp, default=0),
            "build_ms": round(build_ms, 6),
            "baseline_ms": round(baseline_ms, 6),
            "indexed_ms": round(indexed_ms, 6),
            "speedup": round(
                baseline_ms / indexed_ms, 2
            ),
            "end_to_end_speedup": round(
                baseline_ms / (
                    build_ms + indexed_ms
                ),
                2,
            ),
            "correctness": True,
        }

        rows.append(row)

        print(row)

    output = Path("results/suffix_benchmark.csv")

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

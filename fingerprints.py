
import csv
import random
import statistics
import time
from pathlib import Path

from algorithms import (
    naive_duplicates,
    fingerprint_duplicates,
)


def measure(function, *args):
    times = []

    # Warm-up
    function(*args)

    for _ in range(5):
        start = time.perf_counter_ns()
        result = function(*args)
        elapsed = time.perf_counter_ns() - start

        times.append(elapsed / 1_000_000)

    return result, statistics.median(times)


def run_experiment():
    rng = random.Random(42)

    sizes = [20, 1000, 5000]
    widths = [4, 8, 16, 32, 64]

    rows = []

    for size in sizes:
        unique_count = max(1, int(size * 0.8))

        descriptions = [
            f"Marketplace product description {i}"
            for i in range(unique_count)
        ]

        # Introduce controlled duplicate descriptions
        descriptions += rng.choices(
            descriptions,
            k=size - unique_count,
        )

        rng.shuffle(descriptions)

        naive_result, naive_ms = measure(
            naive_duplicates,
            descriptions,
        )

        expected, naive_comparisons = naive_result

        for bits in widths:
            hash_result, hash_ms = measure(
                fingerprint_duplicates,
                descriptions,
                bits,
            )

            duplicates, comparisons, collisions = hash_result

            # Verify correctness against the oracle
            assert duplicates == expected

            row = {
                "size": size,
                "bits": bits,
                "duplicates": duplicates,
                "collisions": collisions,
                "naive_comparisons": naive_comparisons,
                "hash_comparisons": comparisons,
                "naive_ms": round(naive_ms, 4),
                "hash_ms": round(hash_ms, 4),
                "speedup": round(
                    naive_ms / hash_ms, 2
                ) if hash_ms else 0,
            }

            rows.append(row)

            print(row)

    Path("results").mkdir(exist_ok=True)

    output = Path("results/fingerprints.csv")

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

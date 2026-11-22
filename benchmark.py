
import csv
import random
import statistics
import time
from pathlib import Path

from algorithms import Product, sequential_access, indirect_access


def benchmark():
    Path("results").mkdir(exist_ok=True)

    sizes = [20, 1000, 10000, 100000]
    trials = 30
    rows = []

    for size in sizes:
        rng = random.Random(42)

        # Generate complete product records
        products: list[Product] = [
            {
                "id": i,
                "title": f"Product {i}",
                "description": "Benchmark product",
                "category": "Electronics/Laptops",
                "price": rng.randint(10000, 100000),
                "stock": 10,
                "version": 1,
            }
            for i in range(1, size + 1)
        ]

        # Create shuffled access order
        indices = list(range(size))
        rng.shuffle(indices)

        # Verify correctness
        expected = sequential_access(products)
        assert expected == indirect_access(products, indices)

        sequential_times = []
        indirect_times = []

        # Warm-up
        for _ in range(5):
            sequential_access(products)
            indirect_access(products, indices)

        # Measure execution time
        for trial in range(trials):
            start = time.perf_counter_ns()
            sequential_access(products)
            seq_ms = (time.perf_counter_ns() - start) / 1_000_000

            start = time.perf_counter_ns()
            indirect_access(products, indices)
            ind_ms = (time.perf_counter_ns() - start) / 1_000_000

            # Alternate measurement order to reduce bias
            if trial % 2 == 0:
                sequential_times.append(seq_ms)
                indirect_times.append(ind_ms)
            else:
                sequential_times.append(seq_ms)
                indirect_times.append(ind_ms)

        sequential_ms = statistics.median(sequential_times)
        indirect_ms = statistics.median(indirect_times)

        rows.append({
            "size": size,
            "sequential_ms": round(sequential_ms, 4),
            "indirect_ms": round(indirect_ms, 4),
            "ratio": round(
                indirect_ms / sequential_ms, 2
            ) if sequential_ms else 0,
        })

    # Save results
    output = Path("results/hardware_benchmark.csv")

    with output.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "size",
                "sequential_ms",
                "indirect_ms",
                "ratio",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nHardware Performance Benchmark")
    print("-" * 60)

    for row in rows:
        print(
            f"Size: {row['size']:>6} | "
            f"Sequential: {row['sequential_ms']:.4f} ms | "
            f"Indirect: {row['indirect_ms']:.4f} ms | "
            f"Ratio: {row['ratio']:.2f}x"
        )

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    benchmark()

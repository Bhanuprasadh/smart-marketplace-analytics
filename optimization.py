
import csv
import random
import statistics
import time
from pathlib import Path

from algorithms import (
    Product,
    linear_search,
    build_category_index,
    indexed_search,
)


def generate_products(size: int) -> list[Product]:

    rng = random.Random(42)

    categories = [
        "Electronics/Laptops",
        "Electronics/Phones",
        "Electronics/Accessories",
        "Home/Furniture",
    ]

    products: list[Product] = [
        {
            "id": i,
            "title": f"Product {i}",
            "description": f"Description {i}",
            "category": rng.choice(categories),
            "price": rng.randint(1000, 100000),
            "stock": rng.randint(0, 100),
            "version": 1,
        }
        for i in range(1, size + 1)
    ]

    return products


def run_experiment():

    sizes = [20, 1000, 10000, 100000]
    trials = 30

    category = "Electronics/Laptops"
    max_price = 60000

    rows = []

    for size in sizes:

        products = generate_products(size)

        # Measure index construction
        build_times = []

        for _ in range(5):
            start = time.perf_counter_ns()

            index = build_category_index(products)

            elapsed = time.perf_counter_ns() - start

            build_times.append(elapsed / 1_000_000)

        index_build_ms = statistics.median(build_times)

        index = build_category_index(products)

        # Correctness verification
        baseline_results, baseline_operations = linear_search(
            products,
            max_price,
            category,
        )

        optimized_results, optimized_operations = indexed_search(
            index,
            max_price,
            category,
        )

        assert baseline_results == optimized_results

        baseline_times = []
        optimized_times = []

        # Warm-up
        for _ in range(5):
            linear_search(products, max_price, category)
            indexed_search(index, max_price, category)

        def measure_baseline():
            start = time.perf_counter_ns()

            linear_search(products, max_price, category)

            elapsed = time.perf_counter_ns() - start

            baseline_times.append(elapsed / 1_000_000)

        def measure_optimized():
            start = time.perf_counter_ns()

            indexed_search(index, max_price, category)

            elapsed = time.perf_counter_ns() - start

            optimized_times.append(elapsed / 1_000_000)

        # Alternate measurement order
        for trial in range(trials):

            if trial % 2 == 0:
                measure_baseline()
                measure_optimized()
            else:
                measure_optimized()
                measure_baseline()

        baseline_ms = statistics.median(baseline_times)
        optimized_ms = statistics.median(optimized_times)

        speedup = (
            baseline_ms / optimized_ms
            if optimized_ms else 0
        )

        reduction = (
            1 - optimized_operations / baseline_operations
        ) * 100

        savings = baseline_ms - optimized_ms

        break_even = (
            int(index_build_ms / savings) + 1
            if savings > 0 else -1
        )

        row = {
            "size": size,
            "matches": len(baseline_results),
            "baseline_operations": baseline_operations,
            "optimized_operations": optimized_operations,
            "baseline_ms": round(baseline_ms, 6),
            "optimized_ms": round(optimized_ms, 6),
            "index_build_ms": round(index_build_ms, 6),
            "speedup": round(speedup, 2),
            "operation_reduction": round(reduction, 2),
            "break_even_queries": break_even,
        }

        rows.append(row)

        print(row)

    Path("results").mkdir(exist_ok=True)

    output = Path("results/optimization.csv")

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

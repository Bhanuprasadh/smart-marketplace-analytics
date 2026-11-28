
import cProfile
import pstats
from pathlib import Path

from algorithms import (
    load_products,
    linear_search,
    build_category_index,
    indexed_search,
)


def run_profiling():

    products = load_products("data/products_1000.csv")

    index = build_category_index(products)

    category = products[0]["category"]
    max_price = 60000
    repetitions = 1000

    Path("results").mkdir(exist_ok=True)

    # Profile baseline search
    baseline_profiler = cProfile.Profile()

    baseline_profiler.enable()

    for _ in range(repetitions):
        linear_search(
            products,
            max_price,
            category,
        )

    baseline_profiler.disable()

    print("\nBASELINE SEARCH PROFILE")
    print("=" * 60)

    baseline_stats = pstats.Stats(baseline_profiler)

    baseline_stats.sort_stats("cumulative").print_stats(10)

    baseline_profiler.dump_stats(
        "results/baseline.prof"
    )

    # Profile indexed search
    indexed_profiler = cProfile.Profile()

    indexed_profiler.enable()

    for _ in range(repetitions):
        indexed_search(
            index,
            max_price,
            category,
        )

    indexed_profiler.disable()

    print("\nINDEXED SEARCH PROFILE")
    print("=" * 60)

    indexed_stats = pstats.Stats(indexed_profiler)

    indexed_stats.sort_stats("cumulative").print_stats(10)

    indexed_profiler.dump_stats(
        "results/indexed.prof"
    )

    print("\nProfiling completed successfully.")


if __name__ == "__main__":
    run_profiling()
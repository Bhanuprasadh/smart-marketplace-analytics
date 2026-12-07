
import csv
import gc
import random
import statistics
import time
import tracemalloc

from pathlib import Path

from suffix_array import (
    SuffixArrayIndex,
    naive_substring_search,
)

from suffix_automaton import SuffixAutomatonIndex

from suffix_benchmark import (
    generate_descriptions,
    measure,
)


def build_index(constructor, descriptions):

    start = time.perf_counter_ns()

    index = constructor(descriptions)

    elapsed = (
        time.perf_counter_ns() - start
    ) / 1_000_000

    return index, elapsed


def measure_memory(constructor, descriptions):

    gc.collect()
    tracemalloc.start()

    try:

        index = constructor(descriptions)

        current, peak = tracemalloc.get_traced_memory()

        return current / 1024, peak / 1024

    finally:

        tracemalloc.stop()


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

        sa, sa_build = build_index(
            SuffixArrayIndex, descriptions
        )

        sam, sam_build = build_index(
            SuffixAutomatonIndex, descriptions
        )

        def baseline(pattern):

            return naive_substring_search(
                descriptions, pattern
            )

        methods = {
            "naive": baseline,
            "suffix_array": sa.search,
            "automaton": sam.search,
        }

        timings = {
            name: []
            for name in methods
        }

        # Warm-up and correctness checks
        for pattern in patterns:

            expected = baseline(pattern)

            assert sa.search(pattern) == expected
            assert sam.search(pattern) == expected

        names = list(methods)

        # Rotate execution order
        for trial in range(6):

            offset = trial % len(names)

            order = names[offset:] + names[:offset]

            results = {}

            for name in order:

                result, elapsed = measure(
                    methods[name], queries
                )

                results[name] = result
                timings[name].append(elapsed)

            assert (
                results["naive"]
                == results["suffix_array"]
                == results["automaton"]
            )

        naive_ms = statistics.median(
            timings["naive"]
        )

        sa_ms = statistics.median(
            timings["suffix_array"]
        )

        sam_ms = statistics.median(
            timings["automaton"]
        )

        sa_memory, sa_peak = measure_memory(
            SuffixArrayIndex, descriptions
        )

        sam_memory, sam_peak = measure_memory(
            SuffixAutomatonIndex, descriptions
        )

        row = {
            "size": size,
            "queries": len(queries),
            "text_length": sum(
                len(text.casefold())
                for text in descriptions.values()
            ),
            "suffix_count": len(sa.sa),
            "automaton_states": sam.state_count,
            "automaton_transitions": sam.transition_count,
            "automaton_clones": sam.clone_count,
            "naive_ms": round(naive_ms, 6),
            "suffix_array_ms": round(sa_ms, 6),
            "automaton_ms": round(sam_ms, 6),
            "suffix_array_build_ms": round(sa_build, 6),
            "automaton_build_ms": round(sam_build, 6),
            "suffix_array_memory_kib": round(sa_memory, 3),
            "automaton_memory_kib": round(sam_memory, 3),
            "suffix_array_peak_kib": round(sa_peak, 3),
            "automaton_peak_kib": round(sam_peak, 3),
            "suffix_array_speedup": round(
                naive_ms / sa_ms, 2
            ),
            "automaton_speedup": round(
                naive_ms / sam_ms, 2
            ),
            "correctness": True,
        }

        rows.append(row)

        print(row)

        del methods, sa, sam

    output = Path(
        "results/automaton_benchmark.csv"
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

"""Module 1 (Sessions 1-6): Algorithm Engineering and Hardware-Aware Analysis."""

from __future__ import annotations

import cProfile
import hashlib
import io
import math
import pstats
import random
from dataclasses import dataclass
from typing import Callable

from smsrtas.models import Product


@dataclass(frozen=True, slots=True)
class CostModelEstimate:
    n: int
    ram_operations: int
    block_size: int
    block_transfers: int
    parallel_work: int
    parallel_span: int


def estimate_scan_costs(n: int, block_size: int = 16, leaf_chunk: int = 8) -> CostModelEstimate:
    """Compute RAM, external-memory block transfer, and work-span costs for a scan."""
    if n < 0 or block_size <= 0 or leaf_chunk <= 0:
        raise ValueError("Invalid cost model parameters")
    blocks = math.ceil(n / block_size) if n else 0
    if n == 0:
        span = 0
    else:
        span = math.ceil(math.log2(max(1, math.ceil(n / leaf_chunk)))) + min(n, leaf_chunk)
    return CostModelEstimate(
        n=n,
        ram_operations=n,
        block_size=block_size,
        block_transfers=blocks,
        parallel_work=n,
        parallel_span=span,
    )


def linear_search(
    products: list[Product],
    max_price: int,
    category: str = "Electronics/Laptops",
) -> tuple[list[Product], int]:
    """Exact baseline scan returning in-stock products in category up to max_price."""
    results: list[Product] = []
    operations = 0
    for product in products:
        operations += 1
        if (
            product["category"] == category
            and product["price"] <= max_price
            and product["stock"] > 0
        ):
            results.append(product)
    return results, operations


def sequential_access(products: list[Product]) -> int:
    """Sum product prices in contiguous sequential order."""
    total = 0
    for product in products:
        total += product["price"]
    return total


def indirect_access(products: list[Product], indices: list[int]) -> int:
    """Sum product prices through indirect shuffled index references."""
    total = 0
    for index in indices:
        total += products[index]["price"]
    return total


def branch_heavy_filter(prices: list[int], stocks: list[int], max_price: int) -> int:
    """Count matching items using data-dependent conditional branches."""
    count = 0
    for price, stock in zip(prices, stocks):
        if price <= max_price:
            if stock > 0:
                count += 1
    return count


def branch_light_filter(prices: list[int], stocks: list[int], max_price: int) -> int:
    """Count matching items using branchless boolean arithmetic."""
    count = 0
    for price, stock in zip(prices, stocks):
        count += (price <= max_price) & (stock > 0)
    return count


def supplied_numa_gpu_trace() -> list[dict[str, str | float]]:
    """Return supplied NUMA & GPU host/device memory hierarchy trace for Session 2."""
    return [
        {
            "architecture": "Single-socket L1/L2 contiguous",
            "transfer_gb_s": 64.0,
            "latency_ns": 4.0,
            "note": "Hardware prefetcher active; sequential stride-1",
        },
        {
            "architecture": "NUMA remote-socket access",
            "transfer_gb_s": 24.5,
            "latency_ns": 115.0,
            "note": "Cross-socket interconnect penalty (~2.1x slower)",
        },
        {
            "architecture": "GPU PCIe host-to-device + kernel",
            "transfer_gb_s": 12.8,
            "latency_ns": 8500.0,
            "note": "Host/device copy dominates small-batch N<=1000 scans",
        },
    ]


class DynamicBuffer:
    """Doubling dynamic array recording resizing copies, accounting, and potential."""

    def __init__(self) -> None:
        self.capacity = 1
        self.data: list[object | None] = [None] * self.capacity
        self.size = 0
        self.total_copies = 0

    def potential(self) -> int:
        """Potential function Phi(D) = 2 * size - capacity (>= 0 after first insert)."""
        return max(0, 2 * self.size - self.capacity)

    def append(self, item: object) -> int:
        copies = 0
        if self.size == self.capacity:
            self.capacity *= 2
            new_data: list[object | None] = [None] * self.capacity
            for i in range(self.size):
                new_data[i] = self.data[i]
                copies += 1
            self.data = new_data

        self.data[self.size] = item
        self.size += 1
        self.total_copies += copies
        return copies

    def trace_append(self, item: object) -> dict[str, int]:
        phi_before = self.potential()
        copies = self.append(item)
        actual_cost = 1 + copies
        phi_after = self.potential()
        amortised_cost = actual_cost + (phi_after - phi_before)
        return {
            "size": self.size,
            "capacity": self.capacity,
            "copies": copies,
            "actual_cost": actual_cost,
            "phi_before": phi_before,
            "phi_after": phi_after,
            "amortised_cost": amortised_cost,
            "total_copies": self.total_copies,
        }


def fingerprint(text: str, bits: int = 64) -> int:
    """Compute a deterministic truncated SHA-256 fingerprint of `bits` width."""
    if not 1 <= bits <= 256:
        raise ValueError("bits must be between 1 and 256")
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    value = int.from_bytes(digest, byteorder="big")
    return value & ((1 << bits) - 1)


def naive_duplicates(descriptions: list[str]) -> tuple[int, int]:
    """Count exact duplicate pairs via O(n^2) pairwise string comparison."""
    duplicates = 0
    comparisons = 0
    for i in range(len(descriptions)):
        for j in range(i):
            comparisons += 1
            if descriptions[i] == descriptions[j]:
                duplicates += 1
    return duplicates, comparisons


def fingerprint_duplicates(
    descriptions: list[str],
    bits: int = 64,
) -> tuple[int, int, int]:
    """Count exact duplicate pairs using hash fingerprints plus exact verification."""
    buckets: dict[int, list[tuple[str, int]]] = {}
    duplicates = 0
    comparisons = 0
    collisions = 0

    for text in descriptions:
        key = fingerprint(text, bits)
        bucket = buckets.setdefault(key, [])
        for i, (original, count) in enumerate(bucket):
            comparisons += 1
            if original == text:
                duplicates += count
                bucket[i] = (original, count + 1)
                break
            collisions += 1
        else:
            bucket.append((text, 1))

    return duplicates, comparisons, collisions


def build_category_index(products: list[Product]) -> dict[str, list[Product]]:
    """Group products by exact category string for indexed lookup."""
    index: dict[str, list[Product]] = {}
    for product in products:
        index.setdefault(product["category"], []).append(product)
    return index


def indexed_search(
    index: dict[str, list[Product]],
    max_price: int,
    category: str = "Electronics/Laptops",
) -> tuple[list[Product], int]:
    """Search only products within the indexed category bucket."""
    results: list[Product] = []
    operations = 0
    for product in index.get(category, []):
        operations += 1
        if product["price"] <= max_price and product["stock"] > 0:
            results.append(product)
    return results, operations


def generate_queries(
    products: list[Product],
    count: int = 200,
    seed: int = 42,
) -> list[tuple[str, int]]:
    """Generate reproducible (category, max_price) workloads."""
    rng = random.Random(seed)
    categories = sorted({p["category"] for p in products}) or ["Electronics/Laptops"]
    return [(rng.choice(categories), rng.randint(15000, 90000)) for _ in range(count)]


def percentile(values: list[float], p: float) -> float:
    """Compute linear-interpolated percentile over a sorted copy of `values`."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * (p / 100.0)
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    frac = index - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def profile_text(fn: Callable[..., object], *args, **kwargs) -> str:
    """Capture cProfile cumulative-time report for `fn(*args, **kwargs)`."""
    profiler = cProfile.Profile()
    profiler.enable()
    fn(*args, **kwargs)
    profiler.disable()
    buf = io.StringIO()
    pstats.Stats(profiler, stream=buf).sort_stats("cumtime").print_stats(10)
    return buf.getvalue()

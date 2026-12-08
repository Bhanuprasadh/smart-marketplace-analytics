"""Module 3 (Sessions 13-18): Probabilistic Data Structures and Duplicate Detection."""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from typing import Iterable


# ============================================================
# SESSION 13 — BLOOM, SCALABLE, COUNTING & CUCKOO FILTERS
# ============================================================

class BloomFilter:
    """Standard space-efficient Bloom filter with no false negatives on insertions."""

    def __init__(self, capacity: int = 1000, false_positive_rate: float = 0.01):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if not 0 < false_positive_rate < 1:
            raise ValueError("false_positive_rate must be between 0 and 1")
        self.capacity = capacity
        self.target_fp_rate = false_positive_rate
        self.bit_count = max(
            1,
            math.ceil(-(capacity * math.log(false_positive_rate)) / (math.log(2) ** 2)),
        )
        self.hash_count = max(1, round((self.bit_count / capacity) * math.log(2)))
        self.bits = bytearray(math.ceil(self.bit_count / 8))
        self.inserted = 0

    def _positions(self, value: str) -> Iterable[int]:
        first = int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big")
        second = int.from_bytes(hashlib.blake2b(value.encode(), digest_size=8).digest(), "big")
        for i in range(self.hash_count):
            yield (first + i * second) % self.bit_count

    def add(self, value: str) -> None:
        for position in self._positions(value):
            self.bits[position // 8] |= 1 << (position % 8)
        self.inserted += 1

    def contains(self, value: str) -> bool:
        return all(
            self.bits[position // 8] & (1 << (position % 8))
            for position in self._positions(value)
        )

    def theoretical_fp_rate(self) -> float:
        exponent = -(self.hash_count * self.inserted) / self.bit_count
        return (1.0 - math.exp(exponent)) ** self.hash_count


class ScalableBloomFilter:
    """Scalable Bloom filter adding slices with tightening error ratios on growth."""

    def __init__(
        self,
        initial_capacity: int = 100,
        false_positive_rate: float = 0.01,
        growth_factor: int = 2,
        tightening_ratio: float = 0.5,
    ):
        self.initial_capacity = initial_capacity
        self.false_positive_rate = false_positive_rate
        self.growth_factor = growth_factor
        self.tightening_ratio = tightening_ratio
        self.filters: list[BloomFilter] = [
            BloomFilter(
                capacity=initial_capacity,
                false_positive_rate=false_positive_rate * (1.0 - tightening_ratio),
            )
        ]

    def add(self, value: str) -> None:
        if self.contains(value):
            return
        current = self.filters[-1]
        if current.inserted >= current.capacity:
            next_capacity = current.capacity * self.growth_factor
            next_fp = current.target_fp_rate * self.tightening_ratio
            current = BloomFilter(capacity=next_capacity, false_positive_rate=max(1e-6, next_fp))
            self.filters.append(current)
        current.add(value)

    def contains(self, value: str) -> bool:
        return any(f.contains(value) for f in self.filters)


class CountingBloomFilter:
    """Counting Bloom filter supporting safe decrement/deletion."""

    def __init__(self, capacity: int = 1000, false_positive_rate: float = 0.01):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if not 0 < false_positive_rate < 1:
            raise ValueError("false_positive_rate must be between 0 and 1")
        self.size = max(1, math.ceil(-(capacity * math.log(false_positive_rate)) / (math.log(2) ** 2)))
        self.hash_count = max(1, round((self.size / capacity) * math.log(2)))
        self.counts = [0] * self.size

    def _positions(self, value: str) -> Iterable[int]:
        first = int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big")
        second = int.from_bytes(hashlib.blake2b(value.encode(), digest_size=8).digest(), "big")
        for index in range(self.hash_count):
            yield (first + index * second) % self.size

    def add(self, value: str) -> None:
        for position in self._positions(value):
            self.counts[position] += 1

    def remove(self, value: str) -> bool:
        positions = list(self._positions(value))
        if not all(self.counts[position] > 0 for position in positions):
            return False
        for position in positions:
            self.counts[position] -= 1
        return True

    def contains(self, value: str) -> bool:
        return all(self.counts[position] > 0 for position in self._positions(value))


class CuckooFilter:
    """Cuckoo filter supporting compact fingerprint storage, relocation, and deletion."""

    def __init__(self, buckets: int = 128, slots: int = 4, seed: int = 42):
        if buckets <= 0 or slots <= 0:
            raise ValueError("invalid cuckoo capacity")
        self.buckets = buckets
        self.slots = slots
        self.table: list[list[str | None]] = [[None] * slots for _ in range(buckets)]
        self.rng = random.Random(seed)
        self.relocations = 0

    @staticmethod
    def _fingerprint(value: str) -> str:
        digest = hashlib.blake2b(value.encode(), digest_size=2).digest()
        fp = int.from_bytes(digest, "big")
        return f"{max(1, fp):04x}"

    def _i1(self, value: str) -> int:
        digest = int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big")
        return digest % self.buckets

    def _i2(self, i1: int, fingerprint: str) -> int:
        fp_hash = int.from_bytes(hashlib.blake2b(fingerprint.encode(), digest_size=8).digest(), "big")
        return (i1 ^ fp_hash) % self.buckets

    def insert(self, value: str) -> bool:
        fp = self._fingerprint(value)
        i1 = self._i1(value)
        i2 = self._i2(i1, fp)
        for bucket in (i1, i2):
            for index, slot in enumerate(self.table[bucket]):
                if slot is None:
                    self.table[bucket][index] = fp
                    return True
        bucket = i1 if self.rng.random() < 0.5 else i2
        for _ in range(500):
            slot_idx = self.rng.randrange(self.slots)
            displaced = self.table[bucket][slot_idx]
            if displaced is None:
                self.table[bucket][slot_idx] = fp
                return True
            self.table[bucket][slot_idx] = fp
            fp = displaced
            self.relocations += 1
            bucket = self._i2(bucket, fp)
        return False

    def contains(self, value: str) -> bool:
        fp = self._fingerprint(value)
        i1 = self._i1(value)
        i2 = self._i2(i1, fp)
        return fp in self.table[i1] or fp in self.table[i2]

    def remove(self, value: str) -> bool:
        fp = self._fingerprint(value)
        i1 = self._i1(value)
        i2 = self._i2(i1, fp)
        for bucket in (i1, i2):
            for index, slot in enumerate(self.table[bucket]):
                if slot == fp:
                    self.table[bucket][index] = None
                    return True
        return False


# ============================================================
# SESSION 14 — HYPERLOGLOG
# ============================================================

class HyperLogLog:
    """HyperLogLog distinct-count estimator with small-range linear counting and merge."""

    def __init__(self, precision: int = 10, seed: int = 0):
        if not 4 <= precision <= 16:
            raise ValueError("precision must be between 4 and 16")
        self.precision = precision
        self.seed = seed
        self.register_count = 1 << precision
        self.registers = [0] * self.register_count

    def add(self, value: str) -> None:
        payload = f"{self.seed}:{value}".encode() if self.seed else value.encode()
        digest = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        index = digest >> (64 - self.precision)
        remaining = digest & ((1 << (64 - self.precision)) - 1)
        leading = (64 - self.precision) - remaining.bit_length() + 1
        leading = max(1, min(64 - self.precision + 1, leading))
        self.registers[index] = max(self.registers[index], leading)

    def count(self) -> int:
        alpha = {
            16: 0.673,
            32: 0.697,
            64: 0.709,
        }.get(self.register_count, 0.7213 / (1.0 + 1.079 / self.register_count))
        estimate = alpha * (self.register_count ** 2) / sum(2.0 ** -r for r in self.registers)
        if estimate <= 2.5 * self.register_count:
            zeros = self.registers.count(0)
            if zeros:
                estimate = self.register_count * math.log(self.register_count / zeros)
        return round(estimate)

    def merge(self, other: HyperLogLog) -> HyperLogLog:
        if self.precision != other.precision or self.seed != other.seed:
            raise ValueError("incompatible HyperLogLog sketches (precision/seed mismatch)")
        merged = HyperLogLog(self.precision, seed=self.seed)
        merged.registers = [max(a, b) for a, b in zip(self.registers, other.registers)]
        return merged


# ============================================================
# SESSION 15 — COUNT-MIN SKETCH
# ============================================================

class CountMinSketch:
    """Count-Min Sketch for nonnegative frequency estimation with (epsilon, delta) sizing."""

    def __init__(self, width: int = 100, depth: int = 5):
        if width <= 0 or depth <= 0:
            raise ValueError("width and depth must be positive")
        self.width = width
        self.depth = depth
        self.table = [[0] * width for _ in range(depth)]
        self.total_count = 0

    @classmethod
    def from_error_bounds(cls, epsilon: float, delta: float) -> CountMinSketch:
        if not 0 < epsilon < 1 or not 0 < delta < 1:
            raise ValueError("epsilon and delta must be in (0, 1)")
        width = math.ceil(math.e / epsilon)
        depth = math.ceil(math.log(1.0 / delta))
        return cls(width=width, depth=depth)

    def _positions(self, value: str) -> Iterable[tuple[int, int]]:
        for row in range(self.depth):
            digest = hashlib.blake2b(f"{row}:{value}".encode(), digest_size=8).digest()
            yield row, int.from_bytes(digest, "big") % self.width

    def add(self, value: str, count: int = 1) -> None:
        if count < 0:
            raise ValueError("Count-Min supports nonnegative updates")
        for row, column in self._positions(value):
            self.table[row][column] += count
        self.total_count += count

    def estimate(self, value: str) -> int:
        return min(self.table[row][column] for row, column in self._positions(value))


# ============================================================
# SESSION 16 — T-DIGEST
# ============================================================

class TDigest:
    """Centroid-based t-digest summary for tail latency quantiles."""

    def __init__(self, compression: int = 100):
        if compression <= 0:
            raise ValueError("compression must be positive")
        self.compression = compression
        self.centroids: list[list[float]] = []
        self.count = 0

    def add(self, value: float) -> None:
        self.centroids.append([float(value), 1.0])
        self.count += 1
        if len(self.centroids) >= self.compression * 4:
            self._compress()

    def _compress(self) -> None:
        if len(self.centroids) < 2:
            return
        ordered = sorted(self.centroids, key=lambda c: c[0])
        total = sum(w for _, w in ordered)
        merged: list[list[float]] = []
        cur_mean, cur_weight = ordered[0]
        weight_so_far = 0.0

        for mean, weight in ordered[1:]:
            q = (weight_so_far + cur_weight / 2.0) / total
            # Scale limit using k_1(q) tail-aware compression bound
            max_weight = max(1.0, (4.0 * total * q * (1.0 - q)) / self.compression)
            if cur_weight + weight <= max_weight:
                new_weight = cur_weight + weight
                cur_mean = (cur_mean * cur_weight + mean * weight) / new_weight
                cur_weight = new_weight
            else:
                merged.append([cur_mean, cur_weight])
                weight_so_far += cur_weight
                cur_mean, cur_weight = mean, weight
        merged.append([cur_mean, cur_weight])
        self.centroids = merged

    def quantile(self, percentile: float) -> float:
        if not 0 <= percentile <= 1:
            raise ValueError("percentile must be between 0 and 1")
        if not self.centroids:
            return 0.0
        values = sorted(self.centroids, key=lambda c: c[0])
        total = sum(w for _, w in values)
        target = percentile * total
        cumulative = 0.0
        for mean, weight in values:
            cumulative += weight
            if cumulative >= target:
                return mean
        return values[-1][0]


# ============================================================
# SESSION 17 — SHINGLES, MINHASH LSH & SIMHASH
# ============================================================

import re

_SHINGLE_WORD_RE = re.compile(r"[a-z0-9]+")


def shingles(text: str, width: int = 3) -> set[str]:
    """Build k-word shingles from normalized alphanumeric tokens."""
    words = _SHINGLE_WORD_RE.findall(text.lower())
    if not words:
        return set()
    if len(words) < width:
        return {" ".join(words)}
    return {" ".join(words[i:i + width]) for i in range(len(words) - width + 1)}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


class MinHash:
    """MinHash signature generator and unbiased Jaccard similarity estimator."""

    _PRIME = 2_147_483_647

    def __init__(self, permutations: int = 64, seed: int = 42):
        self.permutations = permutations
        self.rng = random.Random(seed)
        self.coefficients = [
            (self.rng.randrange(1, self._PRIME), self.rng.randrange(self._PRIME))
            for _ in range(permutations)
        ]

    def signature(self, values: set[str]) -> tuple[int, ...]:
        if not values:
            return (0,) * self.permutations
        numeric = [
            int.from_bytes(hashlib.blake2b(v.encode(), digest_size=8).digest(), "big") % self._PRIME
            for v in values
        ]
        return tuple(
            min((a * x + b) % self._PRIME for x in numeric)
            for a, b in self.coefficients
        )

    @staticmethod
    def similarity(left: tuple[int, ...], right: tuple[int, ...]) -> float:
        if not left:
            return 0.0
        return sum(a == b for a, b in zip(left, right)) / len(left)


class MinHashLSH:
    """Banding LSH over MinHash signatures to propose near-duplicate candidate pairs."""

    def __init__(self, bands: int = 16, rows_per_band: int = 4):
        if bands <= 0 or rows_per_band <= 0:
            raise ValueError("bands and rows_per_band must be positive")
        self.bands = bands
        self.rows_per_band = rows_per_band
        self.buckets: list[dict[tuple[int, ...], list[int]]] = [
            defaultdict(list) for _ in range(bands)
        ]

    def add(self, doc_id: int, signature: tuple[int, ...]) -> None:
        if len(signature) < self.bands * self.rows_per_band:
            raise ValueError("Signature shorter than bands * rows_per_band")
        for band in range(self.bands):
            start = band * self.rows_per_band
            band_key = signature[start:start + self.rows_per_band]
            self.buckets[band][band_key].append(doc_id)

    def candidate_pairs(self) -> set[tuple[int, int]]:
        pairs: set[tuple[int, int]] = set()
        for bucket_map in self.buckets:
            for ids in bucket_map.values():
                if len(ids) > 1:
                    for i in range(len(ids)):
                        for j in range(i + 1, len(ids)):
                            a, b = sorted((ids[i], ids[j]))
                            pairs.add((a, b))
        return pairs


def simhash(text: str, bits: int = 64) -> int:
    """Compute a `bits`-bit SimHash fingerprint over tokens."""
    weights = [0] * bits
    for token in text.lower().split():
        digest = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")
        for index in range(bits):
            weights[index] += 1 if (digest >> (index % 64)) & 1 else -1
    value = 0
    for index, weight in enumerate(weights):
        if weight > 0:
            value |= 1 << index
    return value


def hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


# ============================================================
# SESSION 18 — MISRA-GRIES & SPACE-SAVING HEAVY HITTERS
# ============================================================

class MisraGries:
    """Misra-Gries deterministic heavy-hitter summary with k counters."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.counters: dict[str, int] = {}

    def add(self, value: str) -> None:
        if value in self.counters:
            self.counters[value] += 1
        elif len(self.counters) < self.capacity:
            self.counters[value] = 1
        else:
            for candidate in list(self.counters):
                self.counters[candidate] -= 1
                if self.counters[candidate] == 0:
                    del self.counters[candidate]

    def ranked(self) -> list[tuple[str, int]]:
        return sorted(self.counters.items(), key=lambda item: (-item[1], item[0]))


class SpaceSaving:
    """Space-Saving heavy-hitter summary tracking counts and max error bounds."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.counters: dict[str, int] = {}
        self.errors: dict[str, int] = {}

    def add(self, value: str) -> None:
        if value in self.counters:
            self.counters[value] += 1
        elif len(self.counters) < self.capacity:
            self.counters[value] = 1
            self.errors[value] = 0
        else:
            min_item = min(self.counters, key=lambda key: (self.counters[key], key))
            min_count = self.counters.pop(min_item)
            self.errors.pop(min_item)
            self.counters[value] = min_count + 1
            self.errors[value] = min_count

    def ranked(self) -> list[tuple[str, int, int]]:
        """Return (item, estimated_count, max_overestimation_error) sorted descending."""
        return sorted(
            [(item, count, self.errors[item]) for item, count in self.counters.items()],
            key=lambda item: (-item[1], item[0]),
        )

"""Module 5 (Sessions 25-30): Streaming and Online Algorithms."""

from __future__ import annotations

import hashlib
import math
import random
import sys
from collections import Counter, OrderedDict, defaultdict, deque
from typing import Iterable, Iterator

from smsrtas.models import Event
from smsrtas.module3_probabilistic import CountMinSketch, HyperLogLog, MisraGries, TDigest


# ============================================================
# SESSION 25 — SINGLE-PASS STREAMING & BOUNDED STATE
# ============================================================

def event_stream_iterator(events: Iterable[Event]) -> Iterator[Event]:
    """Single-pass generator yielding events without retaining the raw history list."""
    for event in events:
        yield event


def bounded_state_report(
    events: Iterable[Event],
    window_seconds: int = 300,
    hll_precision: int = 10,
    cms_width: int = 128,
    cms_depth: int = 5,
    reservoir_k: int = 64,
) -> dict[str, int]:
    """Process an event stream in one pass and measure bounded analytics state bytes."""
    hll = HyperLogLog(precision=hll_precision)
    cms = CountMinSketch(width=cms_width, depth=cms_depth)
    mg = MisraGries(capacity=20)
    sampler = ReservoirSampler(capacity=reservoir_k)
    digest = TDigest(compression=100)
    window = WindowAnalytics(window_seconds=window_seconds)

    processed = 0
    for idx, event in enumerate(event_stream_iterator(events), start=1):
        processed += 1
        hll.add(event.anonymous_user)
        if event.query:
            cms.add(event.query)
            mg.add(event.query)
        sampler.add(event)
        digest.add(float(idx % 50))
        window.add(event)

    state_bytes = (
        sys.getsizeof(hll.registers)
        + sum(sys.getsizeof(row) for row in cms.table)
        + sys.getsizeof(mg.counters)
        + sys.getsizeof(sampler.values)
        + sys.getsizeof(digest.centroids)
        + sys.getsizeof(window.events)
    )
    return {
        "events_processed": processed,
        "window_retained": len(window.events),
        "reservoir_size": len(sampler.values),
        "hll_registers": hll.register_count,
        "analytics_state_bytes": state_bytes,
    }


# ============================================================
# SESSION 26 — SLIDING WINDOWS & RESERVOIR SAMPLING
# ============================================================

class WindowAnalytics:
    """Sliding/tumbling window event aggregator with explicit late-event policy."""

    def __init__(self, window_seconds: int = 300, late_policy: str = "drop"):
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if late_policy not in {"drop", "clamp"}:
            raise ValueError("late_policy must be 'drop' or 'clamp'")
        self.window_seconds = window_seconds
        self.late_policy = late_policy
        self.events: deque[Event] = deque()
        self.max_timestamp = 0
        self.late_events = 0

    def add(self, event: Event) -> bool:
        """Ingest one event; returns False if dropped under the late-event policy."""
        if event.timestamp < 0:
            self.late_events += 1
            return False
        if self.events and event.timestamp < self.max_timestamp - self.window_seconds:
            self.late_events += 1
            if self.late_policy == "drop":
                return False
        if event.timestamp > self.max_timestamp:
            self.max_timestamp = event.timestamp
        cutoff = self.max_timestamp - self.window_seconds
        while self.events and self.events[0].timestamp < cutoff:
            self.events.popleft()
        if event.timestamp >= cutoff:
            self.events.append(event)
        return True

    def totals(self) -> dict[str, int]:
        return dict(Counter(e.event_type for e in self.events))

    def unique_users(self) -> int:
        return len({e.anonymous_user for e in self.events})


class ReservoirSampler:
    """Algorithm R unbiased fixed-size reservoir sampler over the stream seen so far."""

    def __init__(self, capacity: int, seed: int = 42):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.seen = 0
        self.values: list = []
        self.rng = random.Random(seed)

    def add(self, value) -> None:
        self.seen += 1
        if len(self.values) < self.capacity:
            self.values.append(value)
        else:
            idx = self.rng.randrange(self.seen)
            if idx < self.capacity:
                self.values[idx] = value


# ============================================================
# SESSION 27 — FLAJOLET-MARTIN & TIME-BUCKETED HLL
# ============================================================

class FlajoletMartin:
    """Flajolet-Martin distinct estimator using median-of-group-averages."""

    def __init__(self, groups: int = 4, hashes_per_group: int = 8):
        self.groups = groups
        self.hashes_per_group = hashes_per_group
        self.max_trailing_zeros = [[0] * hashes_per_group for _ in range(groups)]

    @staticmethod
    def _rho(value: int) -> int:
        if value == 0:
            return 64
        return (value & -value).bit_length() - 1

    def add(self, value: str) -> None:
        for g in range(self.groups):
            for h in range(self.hashes_per_group):
                digest = hashlib.blake2b(f"{g}:{h}:{value}".encode(), digest_size=8).digest()
                num = int.from_bytes(digest, "big")
                tz = self._rho(num)
                if tz > self.max_trailing_zeros[g][h]:
                    self.max_trailing_zeros[g][h] = tz

    def count(self) -> int:
        phi = 0.77351
        group_estimates = []
        for row in self.max_trailing_zeros:
            avg_r = sum(row) / len(row)
            group_estimates.append((2.0 ** avg_r) / phi)
        group_estimates.sort()
        mid = len(group_estimates) // 2
        return round(group_estimates[mid])


class WindowedHLL:
    """Time-bucketed HyperLogLog sketches supporting valid sliding-window union without subtraction."""

    def __init__(self, bucket_seconds: int = 60, window_buckets: int = 5, precision: int = 10):
        self.bucket_seconds = bucket_seconds
        self.window_buckets = window_buckets
        self.precision = precision
        self.buckets: dict[int, HyperLogLog] = {}
        self.latest_bucket = 0

    def add(self, timestamp: int, user_id: str) -> None:
        if timestamp < 0:
            return
        b_id = timestamp // self.bucket_seconds
        if b_id > self.latest_bucket:
            self.latest_bucket = b_id
        min_bucket = self.latest_bucket - self.window_buckets + 1
        if b_id < min_bucket:
            return
        if b_id not in self.buckets:
            self.buckets[b_id] = HyperLogLog(precision=self.precision)
        self.buckets[b_id].add(user_id)
        for stale in [k for k in self.buckets if k < min_bucket]:
            del self.buckets[stale]

    def count(self) -> int:
        if not self.buckets:
            return 0
        sketches = list(self.buckets.values())
        merged = sketches[0]
        for other in sketches[1:]:
            merged = merged.merge(other)
        return merged.count()


# ============================================================
# SESSION 28 — FREQUENCY JOINS & SET OPERATIONS
# ============================================================

def cms_join_size_estimate(left: CountMinSketch, right: CountMinSketch) -> int:
    """Estimate inner-product join size of two nonnegative streams via minimum row dot-products."""
    if left.width != right.width or left.depth != right.depth:
        raise ValueError("Count-Min Sketches must share width and depth")
    return min(
        sum(a * b for a, b in zip(left.table[r], right.table[r]))
        for r in range(left.depth)
    )


def hll_union_and_jaccard_overlap(
    left_hll: HyperLogLog,
    right_hll: HyperLogLog,
    jaccard_est: float,
) -> dict[str, int | float]:
    """Combine HLL union with MinHash Jaccard to estimate overlap without subtracting registers."""
    union_count = left_hll.merge(right_hll).count()
    # |A ∩ B| ≈ J(A, B) * |A ∪ B|
    intersection_est = round(jaccard_est * union_count)
    return {
        "left_estimate": left_hll.count(),
        "right_estimate": right_hll.count(),
        "union_estimate": union_count,
        "intersection_estimate": intersection_est,
    }


# ============================================================
# SESSION 29 — ONLINE PAGING (LRU vs BELADY) & CONCEPT DRIFT
# ============================================================

class LRUCache:
    """Least-Recently-Used cache tracking hit/miss counts."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.entries: OrderedDict[str, object] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str):
        if key not in self.entries:
            self.misses += 1
            return None
        self.hits += 1
        self.entries.move_to_end(key)
        return self.entries[key]

    def put(self, key: str, value: object) -> None:
        if key in self.entries:
            self.entries.move_to_end(key)
        self.entries[key] = value
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)


def offline_optimal_paging(sequence: list[str], capacity: int) -> int:
    """Belady's offline optimal page-replacement fault count."""
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    cache: set[str] = set()
    faults = 0
    for idx, page in enumerate(sequence):
        if page in cache:
            continue
        faults += 1
        if len(cache) < capacity:
            cache.add(page)
        else:
            future = {
                cand: (sequence[idx + 1:].index(cand) if cand in sequence[idx + 1:] else math.inf)
                for cand in cache
            }
            evict = max(future, key=lambda cand: future[cand])
            cache.remove(evict)
            cache.add(page)
    return faults


def demand_shift(reference: list[str], current: list[str], threshold: float = 0.4) -> bool:
    """Detect distribution shift using Total Variation distance >= threshold."""
    before = Counter(reference)
    after = Counter(current)
    keys = set(before) | set(after)
    if not keys or not before or not after:
        return False
    tb = sum(before.values())
    ta = sum(after.values())
    tv = sum(abs(before[k] / tb - after[k] / ta) for k in keys) / 2.0
    return tv >= threshold


def evaluate_drift_detector(
    stream_categories: list[str],
    shift_index: int,
    window_size: int = 40,
    threshold: float = 0.4,
) -> dict[str, int | float | bool]:
    """Run sliding drift detection to separate false alarms before shift from detection delay after."""
    reference = stream_categories[:window_size]
    false_alarms = 0
    first_alarm_after: int | None = None
    for idx in range(window_size, len(stream_categories)):
        current = stream_categories[idx - window_size + 1:idx + 1]
        alarm = demand_shift(reference, current, threshold=threshold)
        if alarm:
            if idx < shift_index:
                false_alarms += 1
            elif first_alarm_after is None:
                first_alarm_after = idx
    delay = (first_alarm_after - shift_index) if first_alarm_after is not None else -1
    return {
        "threshold": threshold,
        "shift_index": shift_index,
        "detected": first_alarm_after is not None,
        "detection_delay_events": delay,
        "false_alarms": false_alarms,
    }


# ============================================================
# SESSION 30 — INTEGRATED STREAMING PIPELINE
# ============================================================

class StreamingPipeline:
    """Bounded-state streaming analytics pipeline with deduplication, windows, sketches, and drift."""

    def __init__(self, window_seconds: int = 300, hll_precision: int = 10):
        self.seen_keys: set[tuple] = set()
        self.duplicates_removed = 0
        self.late_events = 0
        self.exact_totals: Counter[str] = Counter()
        self.window = WindowAnalytics(window_seconds=window_seconds, late_policy="drop")
        self.hll_lifetime = HyperLogLog(precision=hll_precision)
        self.window_hll = WindowedHLL(bucket_seconds=60, window_buckets=5, precision=hll_precision)
        self.cms = CountMinSketch.from_error_bounds(epsilon=0.02, delta=0.01)
        self.heavy_hitters = MisraGries(capacity=16)
        self.reservoir = ReservoirSampler(capacity=50, seed=42)
        self.category_sequence: list[str] = []

    def process(self, events: Iterable[Event]) -> dict[str, object]:
        for event in sorted(events, key=lambda e: e.timestamp):
            key = (
                event.timestamp,
                event.event_type,
                event.anonymous_user,
                event.product_id,
                event.query,
            )
            if key in self.seen_keys:
                self.duplicates_removed += 1
                continue
            self.seen_keys.add(key)

            accepted = self.window.add(event)
            if not accepted:
                self.late_events += 1
                continue

            self.exact_totals[event.event_type] += 1
            self.hll_lifetime.add(event.anonymous_user)
            self.window_hll.add(event.timestamp, event.anonymous_user)
            if event.query:
                self.cms.add(event.query)
                self.heavy_hitters.add(event.query)
            if event.category:
                self.category_sequence.append(event.category)
            self.reservoir.add(event)

        shift_idx = len(self.category_sequence) // 2
        drift = evaluate_drift_detector(
            self.category_sequence,
            shift_index=shift_idx,
            window_size=min(40, max(10, shift_idx // 2)),
            threshold=0.35,
        ) if len(self.category_sequence) >= 30 else {"detected": False, "detection_delay_events": -1, "false_alarms": 0}

        return {
            "exact_totals": dict(self.exact_totals),
            "duplicates_removed": self.duplicates_removed,
            "late_events": self.late_events,
            "window_events": len(self.window.events),
            "window_unique_exact": self.window.unique_users(),
            "window_unique_hll": self.window_hll.count(),
            "lifetime_unique_hll": self.hll_lifetime.count(),
            "top_queries_mg": self.heavy_hitters.ranked()[:5],
            "reservoir_count": len(self.reservoir.values),
            "drift": drift,
        }

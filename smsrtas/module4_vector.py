"""Module 4 (Sessions 19-24): Vector Search and High-Dimensional Similarity."""

from __future__ import annotations

import hashlib
import heapq
import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

from smsrtas.models import Product

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

# Concept groups map paraphrases onto shared semantic axes while preserving
# exact lexical distinctions on model numbers (handled by BM25).
CONCEPT_GROUPS: list[tuple[str, set[str]]] = [
    ("laptop_compute", {"laptop", "laptops", "computer", "ultrabook", "probook", "workstation", "notebook"}),
    ("portable_light", {"lightweight", "portable", "slim", "thin", "travel", "foldable", "compact"}),
    ("programming_dev", {"programming", "coding", "developer", "compiling", "software", "aerodev"}),
    ("phone_mobile", {"phone", "phones", "smartphone", "mobile", "5g", "oled", "sim", "camera"}),
    ("chair_seating", {"chair", "chairs", "seat", "seating", "stool", "furniture", "armrests"}),
    ("ergonomic_desk", {"ergonomic", "lumbar", "mesh", "desk", "office", "study", "tilt"}),
    ("accessory_io", {"accessory", "accessories", "keyboard", "mouse", "hub", "dock", "docking", "usb", "hdmi", "headset", "sleeve", "stand"}),
    ("performance_gpu", {"gpu", "graphics", "creator", "rtx", "nvme", "ssd", "ram", "16gb"}),
    ("budget_daily", {"budget", "everyday", "daily", "campus", "essential", "entry", "reliable"}),
    ("battery_power", {"battery", "charging", "endurance", "6000mah", "100w", "power", "wireless", "bluetooth"}),
]


def _tokenize_vec(text: str) -> list[str]:
    # Ignore numeric IDs / model suffixes so dense vectors capture semantic concepts
    # while lexical BM25 handles exact model codes like LP-101.
    return [tok for tok in TOKEN_RE.findall(text.lower()) if len(tok) > 1 and not any(ch.isdigit() for ch in tok)]


def fixed_vector(text: str, dimension: int = 32) -> list[float]:
    """Deterministic L2-normalized fixed vector combining semantic concepts and token hashing."""
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    vector = [0.0] * dimension
    toks = _tokenize_vec(text)
    if not toks:
        return vector

    concept_dims = min(len(CONCEPT_GROUPS), max(1, dimension // 2))
    for tok in toks:
        matched_concept = False
        for idx, (_, vocab) in enumerate(CONCEPT_GROUPS):
            if tok in vocab:
                vector[idx % concept_dims] += 2.5
                matched_concept = True
        # Character / token hashing in remaining dimensions
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        start_dim = concept_dims if dimension > concept_dims else 0
        span = dimension - start_dim
        weight = 0.25 if tok.isdigit() else (0.5 if matched_concept else 1.0)
        for j in range(span):
            b = digest[j % len(digest)]
            sign = 1.0 if (b & 1) else -1.0
            vector[start_dim + j] += weight * sign * (b / 255.0)

    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector] if norm else vector


# ============================================================
# SESSION 19 & 20 — METRICS, CONCENTRATION & LSH
# ============================================================

def euclidean_distance(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vector dimensions differ")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def manhattan_distance(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vector dimensions differ")
    return sum(abs(a - b) for a, b in zip(left, right))


def dot_product(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vector dimensions differ")
    return sum(a * b for a, b in zip(left, right))


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vector dimensions differ")
    dot = sum(a * b for a, b in zip(left, right))
    ln = math.sqrt(sum(v * v for v in left))
    rn = math.sqrt(sum(v * v for v in right))
    if not ln or not rn:
        return 0.0
    return dot / (ln * rn)


def hamming_vector_distance(left: list[int], right: list[int]) -> int:
    if len(left) != len(right):
        raise ValueError("vector dimensions differ")
    return sum(a != b for a, b in zip(left, right))


def exhaustive_vector_search(
    query: str,
    documents: dict[int, str],
    k: int = 10,
    dimension: int = 32,
) -> list[tuple[int, float]]:
    """Exact exhaustive cosine-similarity top-k search over fixed document vectors."""
    q_vec = fixed_vector(query, dimension)
    scores = [
        (doc_id, cosine_similarity(q_vec, fixed_vector(text, dimension)))
        for doc_id, text in documents.items()
    ]
    return sorted(scores, key=lambda item: (-item[1], item[0]))[:k]


def distance_concentration_stats(
    vectors: dict[int, list[float]],
    query: list[float],
) -> dict[str, float]:
    """Measure min/max/mean Euclidean distance and relative contrast (max-min)/min."""
    if not vectors:
        return {"min_dist": 0.0, "max_dist": 0.0, "mean_dist": 0.0, "relative_contrast": 0.0}
    dists = [euclidean_distance(query, vec) for vec in vectors.values()]
    d_min = min(dists)
    d_max = max(dists)
    d_mean = sum(dists) / len(dists)
    contrast = (d_max - d_min) / d_min if d_min > 1e-12 else 0.0
    return {
        "min_dist": round(d_min, 6),
        "max_dist": round(d_max, 6),
        "mean_dist": round(d_mean, 6),
        "relative_contrast": round(contrast, 6),
    }


class RandomProjectionLSH:
    """Random-hyperplane LSH for cosine / angular similarity."""

    def __init__(self, dimension: int, tables: int = 8, bands: int = 8, seed: int = 42):
        if dimension <= 0 or tables <= 0 or bands <= 0:
            raise ValueError("invalid LSH dimensions")
        rng = random.Random(seed)
        self.tables = tables
        self.hyperplanes = [
            [[rng.gauss(0, 1) for _ in range(dimension)] for _ in range(bands)]
            for _ in range(tables)
        ]
        self.buckets: list[dict[tuple[int, ...], set[int]]] = [
            defaultdict(set) for _ in range(tables)
        ]

    def _signature(self, vector: list[float], table: int) -> tuple[int, ...]:
        return tuple(
            int(sum(a * b for a, b in zip(vector, plane)) >= 0)
            for plane in self.hyperplanes[table]
        )

    def add(self, document_id: int, vector: list[float]) -> None:
        for table in range(self.tables):
            self.buckets[table][self._signature(vector, table)].add(document_id)

    def candidates(self, vector: list[float]) -> set[int]:
        out: set[int] = set()
        for table in range(self.tables):
            out.update(self.buckets[table].get(self._signature(vector, table), set()))
        return out


class PStableLSH:
    """p-Stable (L2) LSH using Gaussian projections and bucket width `w`."""

    def __init__(
        self,
        dimension: int,
        tables: int = 8,
        hashes_per_table: int = 4,
        bucket_width: float = 0.5,
        seed: int = 42,
    ):
        if dimension <= 0 or tables <= 0 or bucket_width <= 0:
            raise ValueError("invalid p-stable LSH configuration")
        rng = random.Random(seed)
        self.tables = tables
        self.bucket_width = bucket_width
        self.projections = [
            [
                ([rng.gauss(0, 1) for _ in range(dimension)], rng.uniform(0.0, bucket_width))
                for _ in range(hashes_per_table)
            ]
            for _ in range(tables)
        ]
        self.buckets: list[dict[tuple[int, ...], set[int]]] = [
            defaultdict(set) for _ in range(tables)
        ]

    def _signature(self, vector: list[float], table: int) -> tuple[int, ...]:
        return tuple(
            math.floor((sum(a * b for a, b in zip(vector, proj)) + offset) / self.bucket_width)
            for proj, offset in self.projections[table]
        )

    def add(self, document_id: int, vector: list[float]) -> None:
        for table in range(self.tables):
            self.buckets[table][self._signature(vector, table)].add(document_id)

    def candidates(self, vector: list[float]) -> set[int]:
        out: set[int] = set()
        for table in range(self.tables):
            out.update(self.buckets[table].get(self._signature(vector, table), set()))
        return out


# ============================================================
# SESSION 21 — KD-TREE & BALL-TREE WITH PRUNING COUNTERS
# ============================================================

class KDTree:
    """Exact KD-Tree nearest-neighbour search tracking nodes visited."""

    def __init__(self, points: dict[int, list[float]]):
        self.points = points
        self.root = self._build(list(points.items()), 0)
        self.last_nodes_visited = 0

    def _build(self, items: list[tuple[int, list[float]]], depth: int):
        if not items:
            return None
        dim = depth % len(items[0][1])
        items.sort(key=lambda item: item[1][dim])
        mid = len(items) // 2
        doc_id, point = items[mid]
        return {
            "id": doc_id,
            "point": point,
            "left": self._build(items[:mid], depth + 1),
            "right": self._build(items[mid + 1:], depth + 1),
            "axis": dim,
        }

    def nearest(self, query: list[float], k: int = 1) -> list[tuple[int, float]]:
        heap: list[tuple[float, int]] = []
        self.last_nodes_visited = 0

        def visit(node) -> None:
            if node is None:
                return
            self.last_nodes_visited += 1
            dist = euclidean_distance(query, node["point"])
            item = (-dist, -node["id"])
            if len(heap) < k:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)

            axis = node["axis"]
            if query[axis] < node["point"][axis]:
                near, far = node["left"], node["right"]
            else:
                near, far = node["right"], node["left"]
            visit(near)
            if len(heap) < k or abs(query[axis] - node["point"][axis]) < -heap[0][0]:
                visit(far)

        visit(self.root)
        results = [(-neg_id, -neg_d) for neg_d, neg_id in heap]
        return sorted(results, key=lambda item: (item[1], item[0]))


class BallTree:
    """Metric Ball-Tree supporting exact top-k search and node-visit counting."""

    def __init__(self, points: dict[int, list[float]], leaf_size: int = 4):
        self.points = points
        self.leaf_size = max(1, leaf_size)
        self.root = self._build(list(points.items()))
        self.last_nodes_visited = 0

    def _build(self, items: list[tuple[int, list[float]]]):
        if not items:
            return None
        dim = len(items[0][1])
        center = [
            sum(pt[i] for _, pt in items) / len(items)
            for i in range(dim)
        ]
        radius = max(euclidean_distance(pt, center) for _, pt in items)
        if len(items) <= self.leaf_size:
            return {
                "ids": [doc_id for doc_id, _ in items],
                "center": center,
                "radius": radius,
                "left": None,
                "right": None,
            }
        spread_axis = max(
            range(dim),
            key=lambda axis: max(pt[axis] for _, pt in items) - min(pt[axis] for _, pt in items),
        )
        items.sort(key=lambda item: item[1][spread_axis])
        mid = len(items) // 2
        return {
            "ids": [doc_id for doc_id, _ in items],
            "center": center,
            "radius": radius,
            "left": self._build(items[:mid]),
            "right": self._build(items[mid:]),
        }

    def nearest(self, query: list[float], k: int = 1) -> list[tuple[int, float]]:
        if not self.points:
            return []
        heap: list[tuple[float, int]] = []
        self.last_nodes_visited = 0

        def visit(node) -> None:
            if node is None:
                return
            self.last_nodes_visited += 1
            lower_bound = euclidean_distance(query, node["center"]) - node["radius"]
            if len(heap) == k and lower_bound > -heap[0][0]:
                return
            if node["left"] is None and node["right"] is None:
                for doc_id in node["ids"]:
                    dist = euclidean_distance(query, self.points[doc_id])
                    item = (-dist, -doc_id)
                    if len(heap) < k:
                        heapq.heappush(heap, item)
                    elif item > heap[0]:
                        heapq.heapreplace(heap, item)
                return

            # Visit closer child sphere first for tighter pruning bound
            left_d = euclidean_distance(query, node["left"]["center"]) if node["left"] else math.inf
            right_d = euclidean_distance(query, node["right"]["center"]) if node["right"] else math.inf
            first, second = (node["left"], node["right"]) if left_d <= right_d else (node["right"], node["left"])
            visit(first)
            visit(second)

        visit(self.root)
        results = [(-neg_id, -neg_d) for neg_d, neg_id in heap]
        return sorted(results, key=lambda item: (item[1], item[0]))


# ============================================================
# SESSION 22 — GRAPH INDEXES (HNSW, NSG TRACE, DISKANN TRACE)
# ============================================================

class HNSWIndex:
    """Multi-layer Hierarchical Navigable Small World (HNSW) similarity index."""

    def __init__(
        self,
        vectors: dict[int, list[float]],
        m: int = 8,
        ef_construction: int = 24,
        seed: int = 42,
    ):
        self.vectors = dict(vectors)
        self.m = max(2, m)
        self.ef_construction = max(m, ef_construction)
        self.rng = random.Random(seed)
        self.ml = 1.0 / math.log(self.m)
        self.layers: list[dict[int, list[int]]] = []
        self.entry_point: int | None = None
        self.max_level = -1
        self.last_visited = 0

        for doc_id in sorted(self.vectors):
            self._insert(doc_id)

    def _dist(self, left: list[float], right: list[float]) -> float:
        return sum((a - b) ** 2 for a, b in zip(left, right))

    def _search_layer(
        self,
        query: list[float],
        entry: int,
        ef: int,
        level: int,
    ) -> list[tuple[float, int]]:
        visited = {entry}
        entry_d = self._dist(query, self.vectors[entry])
        candidates = [(entry_d, entry)]
        results = [(-entry_d, entry)]

        while candidates:
            c_dist, c_id = heapq.heappop(candidates)
            worst_dist = -results[0][0]
            if c_dist > worst_dist and len(results) >= ef:
                break
            for nb in self.layers[level].get(c_id, ()):
                if nb in visited:
                    continue
                visited.add(nb)
                self.last_visited += 1
                nb_dist = self._dist(query, self.vectors[nb])
                if nb_dist < -results[0][0] or len(results) < ef:
                    heapq.heappush(candidates, (nb_dist, nb))
                    heapq.heappush(results, (-nb_dist, nb))
                    if len(results) > ef:
                        heapq.heappop(results)
        return sorted((-neg_d, doc_id) for neg_d, doc_id in results)

    def _insert(self, doc_id: int) -> None:
        level = min(6, int(-math.log(max(1e-9, self.rng.random())) * self.ml))
        while len(self.layers) <= level:
            self.layers.append({})
        for lv in range(level + 1):
            self.layers[lv][doc_id] = []

        if self.entry_point is None:
            self.entry_point = doc_id
            self.max_level = level
            return

        vec = self.vectors[doc_id]
        cur = self.entry_point
        for lv in range(self.max_level, level, -1):
            best = self._search_layer(vec, cur, ef=1, level=lv)
            if best:
                cur = best[0][1]

        for lv in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(vec, cur, ef=self.ef_construction, level=lv)
            neighbours = [nid for _, nid in found[:self.m] if nid != doc_id]
            self.layers[lv][doc_id] = neighbours
            for nb in neighbours:
                nb_links = self.layers[lv].setdefault(nb, [])
                if doc_id not in nb_links:
                    nb_links.append(doc_id)
                    if len(nb_links) > self.m * 2:
                        nb_vec = self.vectors[nb]
                        nb_links.sort(key=lambda x: self._dist(nb_vec, self.vectors[x]))
                        del nb_links[self.m * 2:]
            if found:
                cur = found[0][1]

        if level > self.max_level:
            self.entry_point = doc_id
            self.max_level = level

    def search(self, query: list[float], k: int = 10, ef_search: int = 24) -> list[int]:
        if self.entry_point is None:
            return []
        self.last_visited = 1
        cur = self.entry_point
        for lv in range(self.max_level, 0, -1):
            best = self._search_layer(query, cur, ef=1, level=lv)
            if best:
                cur = best[0][1]
        found = self._search_layer(query, cur, ef=max(k, ef_search), level=0)
        return [doc_id for _, doc_id in found[:k]]


def nsg_navigation_trace(
    vectors: dict[int, list[float]],
    query: list[float],
    k: int = 5,
) -> dict[str, object]:
    """Guided NSG monotonic navigating-node trace over a fixed navigating graph."""
    if not vectors:
        return {"nav_node": None, "hops": [], "top_k": []}
    centroid = [
        sum(v[i] for v in vectors.values()) / len(vectors)
        for i in range(len(next(iter(vectors.values()))))
    ]
    nav_node = min(vectors, key=lambda doc_id: euclidean_distance(centroid, vectors[doc_id]))
    # Build small-degree monotonic neighbours per node for trace
    ids = sorted(vectors)
    visited = [nav_node]
    cur = nav_node
    for _ in range(min(8, len(ids))):
        cur_d = euclidean_distance(query, vectors[cur])
        candidates = sorted(
            [nid for nid in ids if nid != cur],
            key=lambda nid: euclidean_distance(query, vectors[nid]),
        )[:4]
        nxt = min(candidates, key=lambda nid: euclidean_distance(query, vectors[nid]))
        if euclidean_distance(query, vectors[nxt]) < cur_d:
            cur = nxt
            visited.append(cur)
        else:
            break
    top_k = sorted(ids, key=lambda nid: euclidean_distance(query, vectors[nid]))[:k]
    return {"nav_node": nav_node, "hops": visited, "top_k": top_k}


@dataclass(frozen=True, slots=True)
class DiskANNTrace:
    """Supplied DiskANN SSD-resident Vamana graph trace for Session 22."""
    label: str
    beam_width: int
    disk_reads: int
    candidates: int
    recall_at_10: float
    ram_mb: float


def supplied_diskann_traces() -> list[DiskANNTrace]:
    return [
        DiskANNTrace("Supplied DiskANN (beam=16)", 16, 14, 48, 0.86, 12.4),
        DiskANNTrace("Supplied DiskANN (beam=32)", 32, 26, 92, 0.94, 12.4),
        DiskANNTrace("Supplied DiskANN (beam=64)", 64, 47, 170, 0.98, 12.4),
    ]


# ============================================================
# SESSION 23 — IVF, PRODUCT QUANTIZATION, OPQ & RESIDUAL TRACE
# ============================================================

class IVFIndex:
    """K-means coarse Inverted File (IVF) vector index."""

    def __init__(self, vectors: dict[int, list[float]], clusters: int = 8, iters: int = 6, seed: int = 42):
        if not vectors:
            self.centroids: list[list[float]] = []
            self.lists: list[list[int]] = []
            return
        ids = sorted(vectors)
        rng = random.Random(seed)
        rng.shuffle(ids)
        k = min(clusters, len(ids))
        dim = len(vectors[ids[0]])
        self.centroids = [vectors[ids[i]][:] for i in range(k)]

        for _ in range(iters):
            groups: list[list[int]] = [[] for _ in range(k)]
            for doc_id, vec in vectors.items():
                c = min(range(k), key=lambda idx: sum((a - b) ** 2 for a, b in zip(vec, self.centroids[idx])))
                groups[c].append(doc_id)
            for idx, group in enumerate(groups):
                if group:
                    self.centroids[idx] = [
                        sum(vectors[doc_id][d] for doc_id in group) / len(group)
                        for d in range(dim)
                    ]

        self.lists = [[] for _ in range(k)]
        for doc_id, vec in vectors.items():
            c = min(range(k), key=lambda idx: sum((a - b) ** 2 for a, b in zip(vec, self.centroids[idx])))
            self.lists[c].append(doc_id)

    def search(self, query: list[float], probes: int = 2) -> list[int]:
        if not self.centroids:
            return []
        ranked = sorted(
            range(len(self.centroids)),
            key=lambda idx: sum((a - b) ** 2 for a, b in zip(query, self.centroids[idx])),
        )
        candidates: list[int] = []
        for idx in ranked[:max(1, probes)]:
            candidates.extend(self.lists[idx])
        return candidates


class ProductQuantizer:
    """Subspace Product Quantizer (PQ) trained with k-means codebooks."""

    def __init__(self, subvectors: int = 4, codebooks: int = 8, seed: int = 42):
        if subvectors <= 0 or codebooks <= 0:
            raise ValueError("invalid quantizer settings")
        self.subvectors = subvectors
        self.codebooks = codebooks
        self.seed = seed
        self.centroids: list[list[list[float]]] = []
        self.sub_dim = 0

    def fit(self, train_vectors: list[list[float]], iters: int = 6) -> None:
        if not train_vectors:
            raise ValueError("training set cannot be empty")
        dim = len(train_vectors[0])
        if dim % self.subvectors != 0:
            raise ValueError("vector length must divide by subvectors")
        self.sub_dim = dim // self.subvectors
        rng = random.Random(self.seed)
        self.centroids = []

        for m in range(self.subvectors):
            start, end = m * self.sub_dim, (m + 1) * self.sub_dim
            subs = [vec[start:end] for vec in train_vectors]
            k = min(self.codebooks, len(subs))
            chosen = rng.sample(subs, k)
            centers = [c[:] for c in chosen]
            for _ in range(iters):
                buckets: list[list[list[float]]] = [[] for _ in range(k)]
                for sub in subs:
                    best = min(range(k), key=lambda idx: sum((a - b) ** 2 for a, b in zip(sub, centers[idx])))
                    buckets[best].append(sub)
                for idx, bucket in enumerate(buckets):
                    if bucket:
                        centers[idx] = [
                            sum(v[d] for v in bucket) / len(bucket)
                            for d in range(self.sub_dim)
                        ]
            self.centroids.append(centers)

    def encode(self, vector: list[float]) -> tuple[int, ...]:
        if not self.centroids:
            # Deterministic fallback codebook if used before explicit fit()
            width = len(vector) // self.subvectors
            return tuple(
                min(
                    range(self.codebooks),
                    key=lambda code: sum((val - (code / max(1, self.codebooks - 1) - 0.5)) ** 2 for val in vector[m * width:(m + 1) * width]),
                )
                for m in range(self.subvectors)
            )
        codes = []
        for m in range(self.subvectors):
            sub = vector[m * self.sub_dim:(m + 1) * self.sub_dim]
            centers = self.centroids[m]
            codes.append(min(range(len(centers)), key=lambda idx: sum((a - b) ** 2 for a, b in zip(sub, centers[idx]))))
        return tuple(codes)

    def decode(self, codes: tuple[int, ...]) -> list[float]:
        out: list[float] = []
        for m, code in enumerate(codes):
            out.extend(self.centroids[m][code])
        return out

    def reconstruction_error(self, vector: list[float]) -> float:
        codes = self.encode(vector)
        if not self.centroids:
            width = len(vector) // self.subvectors
            reconstructed = [
                (code / max(1, self.codebooks - 1) - 0.5)
                for code in codes
                for _ in range(width)
            ]
        else:
            reconstructed = self.decode(codes)
        return euclidean_distance(vector, reconstructed)


def opq_rotation_matrix(dimension: int, seed: int = 42) -> list[list[float]]:
    """Generate a deterministic orthogonal rotation matrix (Gram-Schmidt) for OPQ trace."""
    rng = random.Random(seed)
    basis: list[list[float]] = []
    for _ in range(dimension):
        vec = [rng.gauss(0, 1) for _ in range(dimension)]
        for prev in basis:
            proj = dot_product(vec, prev)
            vec = [v - proj * p for v, p in zip(vec, prev)]
        norm = math.sqrt(sum(v * v for v in vec))
        basis.append([v / norm for v in vec])
    return basis


def rotate_vector(matrix: list[list[float]], vector: list[float]) -> list[float]:
    return [dot_product(row, vector) for row in matrix]


class ResidualQuantizer:
    """Two-stage Residual Quantizer encoding coarse vector + residual error."""

    def __init__(self, subvectors: int = 4, codebooks: int = 8):
        self.stage1 = ProductQuantizer(subvectors=subvectors, codebooks=codebooks, seed=42)
        self.stage2 = ProductQuantizer(subvectors=subvectors, codebooks=codebooks, seed=99)

    def fit(self, train_vectors: list[list[float]]) -> None:
        self.stage1.fit(train_vectors)
        residuals = []
        for vec in train_vectors:
            approx = self.stage1.decode(self.stage1.encode(vec))
            residuals.append([a - b for a, b in zip(vec, approx)])
        self.stage2.fit(residuals)

    def reconstruction_error(self, vector: list[float]) -> float:
        approx1 = self.stage1.decode(self.stage1.encode(vector))
        residual = [a - b for a, b in zip(vector, approx1)]
        approx2 = self.stage2.decode(self.stage2.encode(residual))
        combined = [a + b for a, b in zip(approx1, approx2)]
        return euclidean_distance(vector, combined)


# ============================================================
# SESSION 24 — PREFILTER VS POSTFILTER VECTOR SERVICE
# ============================================================

def filtered_vector_search(
    query: str,
    products: list[Product],
    category: str | None = None,
    max_price: int | None = None,
    k: int = 10,
    strategy: str = "prefilter",
    ann_pool: int = 30,
    dimension: int = 32,
) -> list[tuple[Product, float]]:
    """Compare prefilter (exact metadata slice then vector rank) vs postfilter (ANN pool then filter)."""
    q_vec = fixed_vector(query, dimension)

    def matches_filter(p: Product) -> bool:
        if p["stock"] <= 0:
            return False
        if category and category != "All" and p["category"] != category:
            return False
        if max_price is not None and p["price"] > max_price:
            return False
        return True

    if strategy == "prefilter":
        eligible = [p for p in products if matches_filter(p)]
        scored = [
            (p, cosine_similarity(q_vec, fixed_vector(f"{p['title']} {p['description']}", dimension)))
            for p in eligible
        ]
        return sorted(scored, key=lambda item: (-item[1], item[0]["id"]))[:k]

    if strategy == "postfilter":
        all_scored = [
            (p, cosine_similarity(q_vec, fixed_vector(f"{p['title']} {p['description']}", dimension)))
            for p in products
        ]
        top_ann = sorted(all_scored, key=lambda item: (-item[1], item[0]["id"]))[:ann_pool]
        return [(p, score) for p, score in top_ann if matches_filter(p)][:k]

    raise ValueError(f"Unknown filter strategy: {strategy}")

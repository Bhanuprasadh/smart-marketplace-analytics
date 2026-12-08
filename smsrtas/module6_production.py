"""Module 6 (Sessions 31-36): Production Search, Reranking, Caching, Shards & Evaluation."""

from __future__ import annotations

import math
import random
import re
import time
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Iterable

from smsrtas.models import Product
from smsrtas.module4_vector import cosine_similarity, fixed_vector

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9\-]+")

CONTROLLED_SYNONYMS: dict[str, list[str]] = {
    "portable": ["lightweight"],
    "computer": ["laptop"],
    "coding": ["programming"],
    "developer": ["programming"],
    "seat": ["chair"],
    "smartphone": ["phone"],
    "hub": ["docking", "accessory"],
}

IRREGULAR_LEMMAS: dict[str, str] = {
    "laptops": "laptop",
    "phones": "phone",
    "chairs": "chair",
    "accessories": "accessory",
    "computers": "computer",
    "programmers": "programming",
}


def tokens(text: str, mode: str = "basic") -> list[str]:
    """Tokenize text under 'basic', 'stem', 'lemma', or 'synonym' normalization modes."""
    raw = [t.lower() for t in TOKEN_PATTERN.findall(text) if len(t) > 1]
    if mode == "basic":
        return raw
    if mode == "stem":
        out = []
        for t in raw:
            for suffix in ("ing", "ed", "es", "s"):
                if len(t) > len(suffix) + 3 and t.endswith(suffix):
                    t = t[:-len(suffix)]
                    break
            out.append(t)
        return out
    if mode == "lemma":
        return [IRREGULAR_LEMMAS.get(t, t[:-1] if len(t) > 4 and t.endswith("s") else t) for t in raw]
    if mode == "synonym":
        expanded = list(raw)
        for t in raw:
            expanded.extend(CONTROLLED_SYNONYMS.get(t, []))
        return expanded
    raise ValueError(f"Unknown tokenization mode: {mode}")


# ============================================================
# SESSION 31 — SKIP LIST, GAP CODEC & SORTED POSTINGS
# ============================================================

class SkipList:
    """Probabilistic multi-level SkipList for ordered integer doc IDs."""

    def __init__(self, probability: float = 0.5, seed: int = 42):
        if not 0 < probability < 1:
            raise ValueError("probability must be between 0 and 1")
        self.probability = probability
        self.rng = random.Random(seed)
        self.nodes: dict[int, list[int | None]] = {-1: [None]}
        self.level = 0

    def insert(self, value: int) -> None:
        if value in self.nodes:
            return
        height = 0
        while self.rng.random() < self.probability and height < 16:
            height += 1
        while len(self.nodes[-1]) <= height:
            self.nodes[-1].append(None)
        self.nodes[value] = [None] * (height + 1)
        self.level = max(self.level, height)
        for lv in range(height, -1, -1):
            node = -1
            while self.nodes[node][lv] is not None:
                cand = self.nodes[node][lv]
                if cand is not None and cand < value:
                    node = cand
                else:
                    break
            nxt = self.nodes[node][lv]
            self.nodes[node][lv] = value
            self.nodes[value][lv] = nxt

    def contains(self, value: int) -> bool:
        node = -1
        for lv in range(self.level, -1, -1):
            if lv >= len(self.nodes[node]):
                continue
            while self.nodes[node][lv] is not None:
                cand = self.nodes[node][lv]
                if cand is not None and cand < value:
                    node = cand
                else:
                    break
        nxt = self.nodes[node][0] if self.nodes[node] else None
        return nxt == value


def encode_gaps(sorted_ids: list[int]) -> list[int]:
    """Delta-encode sorted document IDs into gap integers."""
    prev = 0
    gaps: list[int] = []
    for doc_id in sorted_ids:
        gaps.append(doc_id - prev)
        prev = doc_id
    return gaps


def decode_gaps(gaps: list[int]) -> list[int]:
    """Reconstruct sorted document IDs from gap integers."""
    ids: list[int] = []
    prev = 0
    for g in gaps:
        prev += g
        ids.append(prev)
    return ids


def varbyte_encode(numbers: list[int]) -> bytes:
    """Variable-byte encode positive integers for posting gap compression."""
    out = bytearray()
    for n in numbers:
        chunks = []
        while True:
            chunks.append(n & 0x7F)
            n >>= 7
            if n == 0:
                break
        chunks.reverse()
        for i in range(len(chunks) - 1):
            out.append(chunks[i])
        out.append(chunks[-1] | 0x80)
    return bytes(out)


def varbyte_decode(payload: bytes) -> list[int]:
    numbers: list[int] = []
    current = 0
    for byte in payload:
        if byte & 0x80:
            current = (current << 7) | (byte & 0x7F)
            numbers.append(current)
            current = 0
        else:
            current = (current << 7) | byte
    return numbers


def intersect_with_skips(left: list[int], right: list[int]) -> tuple[list[int], int]:
    """Intersect two sorted posting lists using static sqrt(n) skip pointers."""
    if not left or not right:
        return [], 0
    skip_l = max(1, math.isqrt(len(left)))
    skip_r = max(1, math.isqrt(len(right)))
    i, j = 0, 0
    steps = 0
    result: list[int] = []
    while i < len(left) and j < len(right):
        steps += 1
        if left[i] == right[j]:
            result.append(left[i])
            i += 1
            j += 1
        elif left[i] < right[j]:
            if i + skip_l < len(left) and left[i + skip_l] <= right[j]:
                while i + skip_l < len(left) and left[i + skip_l] <= right[j]:
                    i += skip_l
                    steps += 1
            else:
                i += 1
        else:
            if j + skip_r < len(right) and right[j + skip_r] <= left[i]:
                while j + skip_r < len(right) and right[j + skip_r] <= left[i]:
                    j += skip_r
                    steps += 1
            else:
                j += 1
    return result, steps


# ============================================================
# SESSION 31 & 32 — INVERTED INDEX & BM25
# ============================================================

class InvertedIndex:
    """Sorted-posting inverted index with BM25 ranking (k1=1.2, b=0.75) and global stats."""

    def __init__(
        self,
        documents: dict[int, str],
        token_mode: str = "basic",
        k1: float = 1.2,
        b: float = 0.75,
        global_doc_count: int | None = None,
        global_df: dict[str, int] | None = None,
        global_avg_length: float | None = None,
    ):
        self.documents = documents
        self.token_mode = token_mode
        self.k1 = k1
        self.b = b
        self.postings: dict[str, list[int]] = defaultdict(list)
        self.term_freqs: dict[int, Counter[str]] = {}
        self.document_lengths: dict[int, int] = {}

        for doc_id in sorted(documents):
            doc_tokens = tokens(documents[doc_id], mode=token_mode)
            self.document_lengths[doc_id] = len(doc_tokens)
            tf = Counter(doc_tokens)
            self.term_freqs[doc_id] = tf
            for term in tf:
                self.postings[term].append(doc_id)

        self.local_avg_length = (
            sum(self.document_lengths.values()) / len(self.document_lengths)
            if self.document_lengths
            else 0.0
        )
        self.global_doc_count = global_doc_count or len(self.documents)
        self.global_df = global_df
        self.global_avg_length = (
            global_avg_length if global_avg_length is not None else self.local_avg_length
        )

    def intersect_and(self, terms: list[str]) -> list[int]:
        """Exact Boolean AND query over sorted posting lists with skip pointers."""
        if not terms:
            return []
        lists = [self.postings.get(t.lower(), []) for t in terms]
        lists.sort(key=len)
        cur = lists[0]
        for nxt in lists[1:]:
            cur, _ = intersect_with_skips(cur, nxt)
        return cur

    def search(self, query: str, k: int = 20, query_mode: str | None = None) -> list[tuple[int, float]]:
        mode = query_mode or self.token_mode
        q_tokens = tokens(query, mode=mode)
        scores: dict[int, float] = defaultdict(float)
        n_docs = self.global_doc_count
        avgdl = self.global_avg_length

        for term in set(q_tokens):
            posting = self.postings.get(term, [])
            if not posting:
                continue
            df = self.global_df.get(term, len(posting)) if self.global_df is not None else len(posting)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for doc_id in posting:
                tf = self.term_freqs[doc_id][term]
                dl = self.document_lengths[doc_id]
                norm_dl = dl / avgdl if avgdl else 0.0
                denom = tf + self.k1 * (1.0 - self.b + self.b * norm_dl)
                scores[doc_id] += idf * ((tf * (self.k1 + 1.0)) / denom) if denom else 0.0

        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


# ============================================================
# SESSION 33 — RECIPROCAL RANK FUSION
# ============================================================

def reciprocal_rank_fusion(
    ranked_lists: Iterable[list[int]],
    k: int = 60,
    depth: int | None = None,
) -> list[int]:
    """Combine ranked ID lists via RRF: sum 1 / (k + rank) with deterministic tie-breaking."""
    scores: dict[int, float] = defaultdict(float)
    for ranked in ranked_lists:
        sliced = ranked[:depth] if depth is not None else ranked
        seen_in_list: set[int] = set()
        for rank, doc_id in enumerate(sliced, start=1):
            if doc_id in seen_in_list:
                continue
            seen_in_list.add(doc_id)
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


# ============================================================
# SESSION 34 — SECOND-STAGE RERANKER & VERSION-AWARE CACHE
# ============================================================

def rerank_products(
    query: str,
    candidates: list[Product],
    supplied_scores: dict[int, float] | None = None,
) -> tuple[list[Product], float]:
    """Cross-score query against product title + description and measure stage latency in ms."""
    start = time.perf_counter_ns()
    if supplied_scores is not None:
        ordered = sorted(candidates, key=lambda p: (-supplied_scores.get(p["id"], 0.0), p["id"]))
        elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
        return ordered, elapsed_ms

    q_lower = query.lower().strip()
    q_terms = set(tokens(query))

    def cross_score(p: Product) -> tuple[float, int]:
        title_l = p["title"].lower()
        desc_l = p["description"].lower()
        full_text = f"{title_l} {desc_l}"
        doc_terms = set(tokens(full_text))
        title_terms = set(tokens(title_l))
        phrase_bonus = 2.0 if q_lower and q_lower in full_text else 0.0
        title_overlap = 1.5 * len(q_terms & title_terms)
        term_overlap = float(len(q_terms & doc_terms))
        vec_sim = cosine_similarity(fixed_vector(query), fixed_vector(full_text))
        score = phrase_bonus + title_overlap + term_overlap + vec_sim
        return (-score, p["id"])

    ordered = sorted(candidates, key=cross_score)
    elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
    return ordered, elapsed_ms


class VersionAwareQueryCache:
    """LRU query cache keyed by (query, category, max_price, catalogue_version, model_version)."""

    def __init__(self, max_entries: int = 128):
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self.max_entries = max_entries
        self.entries: OrderedDict[tuple, list[int]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(
        query: str,
        category: str,
        max_price: int,
        catalogue_version: int,
        model_version: str = "v1",
    ) -> tuple:
        return (query.strip().lower(), category, max_price, catalogue_version, model_version)

    def get(self, cache_key: tuple) -> list[int] | None:
        if cache_key not in self.entries:
            self.misses += 1
            return None
        self.hits += 1
        self.entries.move_to_end(cache_key)
        return self.entries[cache_key][:]

    def put(self, cache_key: tuple, result_ids: list[int]) -> None:
        if cache_key in self.entries:
            self.entries.move_to_end(cache_key)
        self.entries[cache_key] = result_ids[:]
        while len(self.entries) > self.max_entries:
            self.entries.popitem(last=False)


# ============================================================
# SESSION 35 — SHARDED RETRIEVAL, REPLICAS & EVALUATION METRICS
# ============================================================

class ShardedSearchEngine:
    """Local hash-sharded BM25 + replica failover engine using global IDF/avgdl stats."""

    def __init__(self, documents: dict[int, str], num_shards: int = 4, replicas_per_shard: int = 2):
        if num_shards <= 0 or replicas_per_shard <= 0:
            raise ValueError("invalid shard/replica count")
        self.num_shards = num_shards
        self.replicas_per_shard = replicas_per_shard
        self.failed_replicas: set[tuple[int, int]] = set()

        # Global corpus statistics so shard BM25 scores match unsharded reference
        global_index = InvertedIndex(documents)
        global_df = {term: len(posting) for term, posting in global_index.postings.items()}
        global_n = len(documents)
        global_avg = global_index.local_avg_length

        shard_docs: list[dict[int, str]] = [{} for _ in range(num_shards)]
        for doc_id, text in documents.items():
            shard_docs[doc_id % num_shards][doc_id] = text

        self.shards: list[list[InvertedIndex]] = [
            [
                InvertedIndex(
                    docs,
                    global_doc_count=global_n,
                    global_df=global_df,
                    global_avg_length=global_avg,
                )
                for _ in range(replicas_per_shard)
            ]
            for docs in shard_docs
        ]

    def fail_replica(self, shard_id: int, replica_id: int) -> None:
        self.failed_replicas.add((shard_id, replica_id))

    def restore_replica(self, shard_id: int, replica_id: int) -> None:
        self.failed_replicas.discard((shard_id, replica_id))

    def search(self, query: str, k: int = 20) -> dict[str, object]:
        shard_results: list[list[tuple[int, float]]] = []
        used_replicas: list[tuple[int, int]] = []
        for s_id in range(self.num_shards):
            chosen_rep = None
            for r_id in range(self.replicas_per_shard):
                if (s_id, r_id) not in self.failed_replicas:
                    chosen_rep = r_id
                    break
            if chosen_rep is None:
                raise RuntimeError(f"All replicas unavailable on shard {s_id}")
            used_replicas.append((s_id, chosen_rep))
            shard_results.append(self.shards[s_id][chosen_rep].search(query, k=k))

        merged: dict[int, float] = {}
        for shard in shard_results:
            for doc_id, score in shard:
                merged[doc_id] = max(merged.get(doc_id, float("-inf")), score)
        ranked = sorted(merged.items(), key=lambda item: (-item[1], item[0]))[:k]
        return {"results": ranked, "used_replicas": used_replicas}


def mrr(judgments: Iterable[list[int]], rankings: Iterable[list[int]]) -> float:
    """Mean Reciprocal Rank across evaluated queries."""
    rr: list[float] = []
    for relevant, ranking in zip(judgments, rankings):
        rel_set = set(relevant)
        rank = next((idx for idx, doc_id in enumerate(ranking, start=1) if doc_id in rel_set), 0)
        rr.append(1.0 / rank if rank else 0.0)
    return sum(rr) / len(rr) if rr else 0.0


def ndcg(relevance: dict[int, int], ranking: list[int], k: int | None = None) -> float:
    """Normalized Discounted Cumulative Gain @ k."""
    sliced = ranking if k is None else ranking[:k]
    dcg = sum(
        (2 ** relevance.get(doc_id, 0) - 1) / math.log2(idx + 1)
        for idx, doc_id in enumerate(sliced, start=1)
    )
    ideal = sorted(relevance.values(), reverse=True)
    if k is not None:
        ideal = ideal[:k]
    idcg = sum((2 ** grade - 1) / math.log2(idx + 1) for idx, grade in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


def ab_experiment_design() -> dict[str, object]:
    """Documented randomised A/B test specification with guardrails (Session 35)."""
    return {
        "hypothesis": "Hybrid RRF + Second-Stage Reranker improves Search Conversion / Click@5 over BM25 baseline.",
        "randomization_unit": "anonymous_user_id (50/50 deterministic hash bucket)",
        "control": "BM25 lexical + structured filters",
        "treatment": "Hybrid RRF (BM25 + fixed vector) + Second-Stage Reranker",
        "primary_metric": "Mean Reciprocal Rank / Click@5",
        "guardrails": [
            "p95 search latency <= 50 ms",
            "Zero-result rate does not increase by > 0.5%",
            "Stale-cache filter violation rate == 0%",
        ],
        "note": "Offline MRR/NDCG and simulated clicks validate candidate quality before live A/B traffic; simulated clicks are not real-user evidence.",
    }

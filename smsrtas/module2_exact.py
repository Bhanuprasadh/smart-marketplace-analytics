"""Module 2 (Sessions 7-12): Advanced Exact Data Structures."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math


# ============================================================
# SESSION 7 — FENWICK TREE & LAZY SEGMENT TREE
# ============================================================

class FenwickTree:
    """Binary Indexed Tree supporting O(log n) point updates and prefix/range sums."""

    def __init__(self, values: list[int]):
        self.n = len(values)
        self.tree = [0] * (self.n + 1)
        for i, value in enumerate(values, start=1):
            self.tree[i] += value
            parent = i + (i & -i)
            if parent <= self.n:
                self.tree[parent] += self.tree[i]

    def update(self, index: int, delta: int) -> None:
        if not 0 <= index < self.n:
            raise IndexError("Invalid index")
        i = index + 1
        while i <= self.n:
            self.tree[i] += delta
            i += i & -i

    def prefix_sum(self, index: int) -> int:
        if not -1 <= index < self.n:
            raise IndexError("Invalid index")
        total = 0
        i = index + 1
        while i > 0:
            total += self.tree[i]
            i -= i & -i
        return total

    def range_sum(self, left: int, right: int) -> int:
        if not 0 <= left <= right < self.n:
            raise IndexError("Invalid range")
        return self.prefix_sum(right) - self.prefix_sum(left - 1)


class LazySegmentTree:
    """Segment tree with lazy propagation for range-add and range-sum queries."""

    def __init__(self, values: list[int]):
        self.n = len(values)
        self.tree = [0] * (4 * self.n)
        self.lazy = [0] * (4 * self.n)
        if self.n:
            self._build(values, 1, 0, self.n - 1)

    def _build(self, values: list[int], node: int, left: int, right: int) -> None:
        if left == right:
            self.tree[node] = values[left]
            return
        mid = (left + right) // 2
        self._build(values, node * 2, left, mid)
        self._build(values, node * 2 + 1, mid + 1, right)
        self.tree[node] = self.tree[node * 2] + self.tree[node * 2 + 1]

    def _apply(self, node: int, left: int, right: int, delta: int) -> None:
        self.tree[node] += (right - left + 1) * delta
        self.lazy[node] += delta

    def _push(self, node: int, left: int, right: int) -> None:
        delta = self.lazy[node]
        if delta == 0 or left == right:
            return
        mid = (left + right) // 2
        self._apply(node * 2, left, mid, delta)
        self._apply(node * 2 + 1, mid + 1, right, delta)
        self.lazy[node] = 0

    def range_add(self, left: int, right: int, delta: int) -> None:
        if not 0 <= left <= right < self.n:
            raise IndexError("Invalid range")
        self._update(1, 0, self.n - 1, left, right, delta)

    def _update(self, node: int, start: int, end: int, left: int, right: int, delta: int) -> None:
        if right < start or end < left:
            return
        if left <= start and end <= right:
            self._apply(node, start, end, delta)
            return
        self._push(node, start, end)
        mid = (start + end) // 2
        self._update(node * 2, start, mid, left, right, delta)
        self._update(node * 2 + 1, mid + 1, end, left, right, delta)
        self.tree[node] = self.tree[node * 2] + self.tree[node * 2 + 1]

    def range_sum(self, left: int, right: int) -> int:
        if not 0 <= left <= right < self.n:
            raise IndexError("Invalid range")
        return self._query(1, 0, self.n - 1, left, right)

    def _query(self, node: int, start: int, end: int, left: int, right: int) -> int:
        if right < start or end < left:
            return 0
        if left <= start and end <= right:
            return self.tree[node]
        self._push(node, start, end)
        mid = (start + end) // 2
        return (
            self._query(node * 2, start, mid, left, right)
            + self._query(node * 2 + 1, mid + 1, end, left, right)
        )


# ============================================================
# SESSION 8 — PERSISTENT CATALOGUE SNAPSHOTS
# ============================================================

@dataclass(frozen=True, slots=True)
class PersistentNode:
    total: int
    left: PersistentNode | None = None
    right: PersistentNode | None = None


class PersistentSegmentTree:
    """Path-copying persistent segment tree preserving all historical versions."""

    def __init__(self, values: list[int]):
        self.n = len(values)
        self.node_count = 0
        self._roots: list[PersistentNode | None] = [
            self._build(values, 0, self.n - 1) if self.n else None
        ]

    @property
    def version_count(self) -> int:
        return len(self._roots)

    def _create_node(
        self,
        total: int,
        left: PersistentNode | None = None,
        right: PersistentNode | None = None,
    ) -> PersistentNode:
        self.node_count += 1
        return PersistentNode(total, left, right)

    def _build(self, values: list[int], left: int, right: int) -> PersistentNode:
        if left == right:
            return self._create_node(values[left])
        mid = (left + right) // 2
        a = self._build(values, left, mid)
        b = self._build(values, mid + 1, right)
        return self._create_node(a.total + b.total, a, b)

    def _get_root(self, version: int) -> PersistentNode:
        if not 0 <= version < self.version_count:
            raise IndexError("Invalid version")
        root = self._roots[version]
        if root is None:
            raise IndexError("Empty tree")
        return root

    def update(self, version: int, index: int, delta: int) -> int:
        if not 0 <= index < self.n:
            raise IndexError("Invalid index")
        root = self._get_root(version)
        new_root = self._update(root, 0, self.n - 1, index, delta)
        self._roots.append(new_root)
        return self.version_count - 1

    def _update(
        self,
        node: PersistentNode,
        left: int,
        right: int,
        index: int,
        delta: int,
    ) -> PersistentNode:
        if left == right:
            return self._create_node(node.total + delta)
        mid = (left + right) // 2
        a, b = node.left, node.right
        assert a is not None and b is not None
        if index <= mid:
            a = self._update(a, left, mid, index, delta)
        else:
            b = self._update(b, mid + 1, right, index, delta)
        return self._create_node(a.total + b.total, a, b)

    def range_sum(self, version: int, left: int, right: int) -> int:
        if not 0 <= left <= right < self.n:
            raise IndexError("Invalid range")
        root = self._get_root(version)
        return self._query(root, 0, self.n - 1, left, right)

    def _query(
        self,
        node: PersistentNode,
        start: int,
        end: int,
        left: int,
        right: int,
    ) -> int:
        if right < start or end < left:
            return 0
        if left <= start and end <= right:
            return node.total
        mid = (start + end) // 2
        assert node.left is not None and node.right is not None
        return (
            self._query(node.left, start, mid, left, right)
            + self._query(node.right, mid + 1, end, left, right)
        )


class FatNodeArray:
    """Fat-node persistence: each slot stores timestamped (version, value) history."""

    def __init__(self, values: list[int]):
        self.slots: list[list[tuple[int, int]]] = [[(0, v)] for v in values]
        self.current_version = 0

    def update(self, index: int, delta: int) -> int:
        self.current_version += 1
        last_val = self.slots[index][-1][1]
        self.slots[index].append((self.current_version, last_val + delta))
        return self.current_version

    def get(self, version: int, index: int) -> int:
        history = self.slots[index]
        # Binary search for largest version <= requested version
        lo, hi = 0, len(history) - 1
        ans = history[0][1]
        while lo <= hi:
            mid = (lo + hi) // 2
            if history[mid][0] <= version:
                ans = history[mid][1]
                lo = mid + 1
            else:
                hi = mid - 1
        return ans

    def range_sum(self, version: int, left: int, right: int) -> int:
        return sum(self.get(version, i) for i in range(left, right + 1))


# ============================================================
# SESSION 9 — SUFFIX ARRAYS, LCP & DC3 TRACE
# ============================================================

def build_suffix_array(text: str) -> list[int]:
    """Prefix-doubling suffix array construction in O(n log^2 n)."""
    n = len(text)
    if n == 0:
        return []
    sa = list(range(n))
    rank = [ord(char) for char in text]
    k = 1
    while k < n:
        def key(i: int) -> tuple[int, int]:
            return (rank[i], rank[i + k] if i + k < n else -1)

        sa.sort(key=key)
        new_rank = [0] * n
        for i in range(1, n):
            prev, curr = sa[i - 1], sa[i]
            new_rank[curr] = new_rank[prev] + int(key(prev) != key(curr))
        rank = new_rank
        if rank[sa[-1]] == n - 1:
            break
        k *= 2
    return sa


def build_lcp(text: str, sa: list[int]) -> list[int]:
    """Kasai's O(n) LCP array construction."""
    n = len(text)
    rank = [0] * n
    lcp = [0] * n
    for i, pos in enumerate(sa):
        rank[pos] = i
    h = 0
    for i in range(n):
        r = rank[i]
        if r == 0:
            h = 0
            continue
        j = sa[r - 1]
        while i + h < n and j + h < n and text[i + h] == text[j + h]:
            h += 1
        lcp[r] = h
        if h > 0:
            h -= 1
    return lcp


def dc3_guided_trace(text: str) -> dict[str, object]:
    """Produce a step-by-step DC3 (skew algorithm) trace on `text`."""
    padded = text + "\x00\x00\x00"
    n = len(text)
    sample_positions = [i for i in range(n) if i % 3 != 0]
    triplets = [(i, padded[i:i + 3]) for i in sample_positions]
    sorted_triplets = sorted(triplets, key=lambda item: item[1])
    ranks: dict[int, int] = {}
    current_rank = 1
    for idx, (pos, tri) in enumerate(sorted_triplets):
        if idx > 0 and tri != sorted_triplets[idx - 1][1]:
            current_rank += 1
        ranks[pos] = current_rank
    mod0_positions = [i for i in range(n) if i % 3 == 0]
    full_sa = build_suffix_array(text)
    return {
        "text": text,
        "sample_positions_mod12": sample_positions,
        "sorted_sample_triplets": [(pos, repr(tri), ranks[pos]) for pos, tri in sorted_triplets],
        "mod0_positions": mod0_positions,
        "merged_suffix_array": full_sa,
    }


class SuffixArrayIndex:
    """Multi-document suffix array + LCP index with document-boundary separators."""

    SEPARATOR = "\x00"

    def __init__(self, descriptions: dict[int, str]):
        parts: list[str] = []
        self.owners: list[int | None] = []
        for product_id, description in descriptions.items():
            text = description.casefold()
            if self.SEPARATOR in text:
                raise ValueError("Reserved separator")
            parts.append(text)
            parts.append(self.SEPARATOR)
            self.owners.extend([product_id] * len(text))
            self.owners.append(None)

        self.text = "".join(parts)
        self.sa = build_suffix_array(self.text)
        self.lcp = build_lcp(self.text, self.sa)

    def search(self, pattern: str) -> list[int]:
        pattern = pattern.casefold()
        if not pattern or self.SEPARATOR in pattern:
            return []
        m = len(pattern)
        left, right = 0, len(self.sa)
        while left < right:
            mid = (left + right) // 2
            pos = self.sa[mid]
            if self.text[pos:pos + m] < pattern:
                left = mid + 1
            else:
                right = mid
        start = left

        right = len(self.sa)
        while left < right:
            mid = (left + right) // 2
            pos = self.sa[mid]
            if self.text[pos:pos + m] <= pattern:
                left = mid + 1
            else:
                right = mid
        end = left

        matches = {
            self.owners[self.sa[i]]
            for i in range(start, end)
            if self.owners[self.sa[i]] is not None
        }
        return sorted(matches)


def naive_substring_search(descriptions: dict[int, str], pattern: str) -> list[int]:
    pattern = pattern.casefold()
    if not pattern or "\x00" in pattern:
        return []
    return sorted(
        pid for pid, desc in descriptions.items() if pattern in desc.casefold()
    )


# ============================================================
# SESSION 10 — SUFFIX AUTOMATA
# ============================================================

@dataclass(slots=True)
class SAMState:
    length: int = 0
    link: int = -1
    transitions: dict[str, int] | None = None

    def __post_init__(self) -> None:
        if self.transitions is None:
            self.transitions = {}


class SuffixAutomaton:
    """Incremental Suffix Automaton tracking states, suffix links, and clone operations."""

    def __init__(self, text: str = ""):
        self.states = [SAMState()]
        self.last = 0
        self.clone_count = 0
        self.clone_events: list[dict[str, object]] = []
        for char in text:
            self.extend(char)

    def extend(self, char: str) -> None:
        if len(char) != 1:
            raise ValueError("Expected one character")
        states = self.states
        current = len(states)
        states.append(SAMState(length=states[self.last].length + 1))
        p = self.last
        while p != -1 and char not in states[p].transitions:
            states[p].transitions[char] = current
            p = states[p].link
        if p == -1:
            states[current].link = 0
        else:
            q = states[p].transitions[char]
            if states[p].length + 1 == states[q].length:
                states[current].link = q
            else:
                clone = len(states)
                states.append(
                    SAMState(
                        length=states[p].length + 1,
                        link=states[q].link,
                        transitions=dict(states[q].transitions),
                    )
                )
                self.clone_count += 1
                self.clone_events.append(
                    {"char": char, "p": p, "q": q, "clone": clone, "clone_len": states[clone].length}
                )
                while p != -1 and states[p].transitions.get(char) == q:
                    states[p].transitions[char] = clone
                    p = states[p].link
                states[q].link = clone
                states[current].link = clone
        self.last = current

    def contains(self, pattern: str) -> bool:
        if not pattern:
            return False
        state = 0
        for char in pattern:
            nxt = self.states[state].transitions.get(char)
            if nxt is None:
                return False
            state = nxt
        return True

    def distinct_substrings(self) -> int:
        return sum(
            state.length - self.states[state.link].length
            for state in self.states[1:]
        )


class SuffixAutomatonIndex:
    """Per-document Suffix Automaton index for exact substring membership."""

    SEPARATOR = "\x00"

    def __init__(self, descriptions: dict[int, str]):
        self.automata: dict[int, SuffixAutomaton] = {}
        for product_id, description in descriptions.items():
            text = description.casefold()
            if self.SEPARATOR in text:
                raise ValueError("Reserved separator")
            self.automata[product_id] = SuffixAutomaton(text)

    @property
    def state_count(self) -> int:
        return sum(len(sam.states) for sam in self.automata.values())

    @property
    def transition_count(self) -> int:
        return sum(
            len(state.transitions)
            for sam in self.automata.values()
            for state in sam.states
        )

    @property
    def clone_count(self) -> int:
        return sum(sam.clone_count for sam in self.automata.values())

    def search(self, pattern: str) -> list[int]:
        pattern = pattern.casefold()
        if not pattern or self.SEPARATOR in pattern:
            return []
        return sorted(
            pid for pid, sam in self.automata.items() if sam.contains(pattern)
        )


# ============================================================
# SESSION 11 — HEAVY-LIGHT DECOMPOSITION & LINK-CUT TREES
# ============================================================

class HLDCategoryTree:
    """Heavy-Light Decomposition backed by a FenwickTree for O(log^2 n) path queries."""

    def __init__(self, parent: dict[str, str | None], values: dict[str, int] | None = None):
        self.parent = dict(parent)
        self.values = dict(values) if values is not None else {node: 0 for node in parent}
        self.children: dict[str, list[str]] = defaultdict(list)
        for node, parent_node in self.parent.items():
            if parent_node is not None:
                if node == parent_node or node in self._ancestors(parent_node):
                    raise ValueError("category cycle")
                self.children[parent_node].append(node)

        self.tour: list[str] = []
        self.sizes: dict[str, int] = {}
        self.depth: dict[str, int] = {}
        self.heavy: dict[str, str | None] = {}
        self.head: dict[str, str] = {}
        self.position: dict[str, int] = {}

        roots = [node for node, p in self.parent.items() if p is None]
        for root in roots:
            self._dfs_sizes(root, 0)
            self._decompose(root, root)

        base_values = [self.values.get(node, 0) for node in self.tour]
        self._fenwick = FenwickTree(base_values)

    def _ancestors(self, node: str) -> set[str]:
        result: set[str] = set()
        seen: set[str] = set()
        while node in self.parent and node not in seen:
            seen.add(node)
            p = self.parent[node]
            if p is None:
                break
            result.add(p)
            node = p
        return result

    def _dfs_sizes(self, node: str, depth: int) -> int:
        self.depth[node] = depth
        size = 1
        heavy_child: str | None = None
        heavy_size = -1
        for child in self.children[node]:
            child_size = self._dfs_sizes(child, depth + 1)
            size += child_size
            if child_size > heavy_size:
                heavy_size = child_size
                heavy_child = child
        self.sizes[node] = size
        self.heavy[node] = heavy_child
        return size

    def _decompose(self, node: str, head: str) -> None:
        self.head[node] = head
        self.position[node] = len(self.tour)
        self.tour.append(node)
        heavy = self.heavy[node]
        if heavy is not None:
            self._decompose(heavy, head)
        for child in self.children[node]:
            if child != heavy:
                self._decompose(child, child)

    def update(self, node: str, delta: int) -> None:
        if node not in self.position:
            raise KeyError(f"Unknown category: {node}")
        self.values[node] = self.values.get(node, 0) + delta
        self._fenwick.update(self.position[node], delta)

    def path_sum(self, left: str, right: str) -> int:
        """Compute exact path sum using heavy-chain jumps and Fenwick range queries."""
        if left not in self.position or right not in self.position:
            raise KeyError("unknown category")
        u, v = left, right
        total = 0
        while self.head[u] != self.head[v]:
            if self.depth[self.head[u]] < self.depth[self.head[v]]:
                u, v = v, u
            chain_head = self.head[u]
            total += self._fenwick.range_sum(self.position[chain_head], self.position[u])
            p = self.parent[chain_head]
            if p is None:
                raise RuntimeError("categories are not connected")
            u = p
        if self.depth[u] > self.depth[v]:
            u, v = v, u
        total += self._fenwick.range_sum(self.position[u], self.position[v])
        return total

    def lca(self, left: str, right: str) -> str:
        u, v = left, right
        while self.head[u] != self.head[v]:
            if self.depth[self.head[u]] < self.depth[self.head[v]]:
                u, v = v, u
            p = self.parent[self.head[u]]
            if p is None:
                raise RuntimeError("categories are not connected")
            u = p
        return u if self.depth[u] <= self.depth[v] else v


class _LCTNode:
    __slots__ = ("name", "val", "sum", "rev", "ch", "p")

    def __init__(self, name: str, val: int = 0) -> None:
        self.name = name
        self.val = val
        self.sum = val
        self.rev = False
        self.ch: list[_LCTNode | None] = [None, None]
        self.p: _LCTNode | None = None


class LinkCutTree:
    """Splay-based Link-Cut Tree supporting dynamic link, cut, and path_sum queries."""

    def __init__(self, values: dict[str, int]):
        self.nodes: dict[str, _LCTNode] = {
            name: _LCTNode(name, val) for name, val in values.items()
        }

    @staticmethod
    def _is_root(x: _LCTNode) -> bool:
        return x.p is None or (x.p.ch[0] is not x and x.p.ch[1] is not x)

    @staticmethod
    def _pull(x: _LCTNode) -> None:
        x.sum = x.val
        if x.ch[0] is not None:
            x.sum += x.ch[0].sum
        if x.ch[1] is not None:
            x.sum += x.ch[1].sum

    @staticmethod
    def _push(x: _LCTNode) -> None:
        if x.rev:
            x.ch[0], x.ch[1] = x.ch[1], x.ch[0]
            if x.ch[0] is not None:
                x.ch[0].rev = not x.ch[0].rev
            if x.ch[1] is not None:
                x.ch[1].rev = not x.ch[1].rev
            x.rev = False

    def _rotate(self, x: _LCTNode) -> None:
        p = x.p
        assert p is not None
        g = p.p
        is_right = p.ch[1] is x
        if not self._is_root(p):
            assert g is not None
            if g.ch[0] is p:
                g.ch[0] = x
            else:
                g.ch[1] = x
        x.p = g
        p.ch[1 if is_right else 0] = x.ch[0 if is_right else 1]
        if p.ch[1 if is_right else 0] is not None:
            p.ch[1 if is_right else 0].p = p  # type: ignore[union-attr]
        x.ch[0 if is_right else 1] = p
        p.p = x
        self._pull(p)
        self._pull(x)

    def _splay(self, x: _LCTNode) -> None:
        stack: list[_LCTNode] = []
        cur = x
        while not self._is_root(cur):
            stack.append(cur)
            assert cur.p is not None
            cur = cur.p
        stack.append(cur)
        while stack:
            self._push(stack.pop())
        while not self._is_root(x):
            p = x.p
            assert p is not None
            if not self._is_root(p):
                g = p.p
                assert g is not None
                if (g.ch[0] is p) == (p.ch[0] is x):
                    self._rotate(p)
                else:
                    self._rotate(x)
            self._rotate(x)

    def _access(self, x: _LCTNode) -> None:
        last: _LCTNode | None = None
        cur: _LCTNode | None = x
        while cur is not None:
            self._splay(cur)
            cur.ch[1] = last
            self._pull(cur)
            last = cur
            cur = cur.p
        self._splay(x)

    def _make_root(self, x: _LCTNode) -> None:
        self._access(x)
        x.rev = not x.rev
        self._push(x)

    def _find_root(self, x: _LCTNode) -> _LCTNode:
        self._access(x)
        while True:
            self._push(x)
            if x.ch[0] is None:
                break
            x = x.ch[0]
        self._splay(x)
        return x

    def connected(self, u: str, v: str) -> bool:
        nu, nv = self.nodes[u], self.nodes[v]
        if nu is nv:
            return True
        return self._find_root(nu) is self._find_root(nv)

    def link(self, u: str, v: str) -> None:
        """Link node u and v; raises ValueError if linking would create a cycle."""
        nu, nv = self.nodes[u], self.nodes[v]
        if self.connected(u, v):
            raise ValueError(f"Link ({u}, {v}) would create a cycle")
        self._make_root(nu)
        nu.p = nv

    def cut(self, u: str, v: str) -> None:
        """Cut the edge between u and v; raises ValueError if no direct edge exists."""
        nu, nv = self.nodes[u], self.nodes[v]
        self._make_root(nu)
        self._access(nv)
        if nv.ch[0] is not nu or nu.ch[1] is not None:
            raise ValueError(f"Edge ({u}, {v}) does not exist")
        nv.ch[0] = None
        nu.p = None
        self._pull(nv)

    def path_sum(self, u: str, v: str) -> int:
        nu, nv = self.nodes[u], self.nodes[v]
        if not self.connected(u, v):
            raise ValueError("Nodes are in different components")
        self._make_root(nu)
        self._access(nv)
        return nv.sum


# ============================================================
# SESSION 12 — OFFLINE MO'S ALGORITHM & BLOCK DECOMPOSITION
# ============================================================

class OfflineRangeDistinct:
    """Offline Mo's algorithm, sqrt-block decomposition, and sorted-block queries."""

    def __init__(self, values: list[int]):
        self.values = list(values)
        self.block_size = max(1, math.isqrt(max(1, len(values))))
        self.movements = 0

        # Precompute sorted blocks for "sort decomposition" range count <= threshold queries
        self.sorted_blocks: list[list[int]] = [
            sorted(self.values[start:start + self.block_size])
            for start in range(0, len(self.values), self.block_size)
        ]

    def square_root_counts(self, left: int, right: int) -> int:
        """Exact range-distinct count using sqrt-block boundary decomposition."""
        if left < 0 or right >= len(self.values) or left > right:
            raise ValueError("invalid range")
        seen: set[int] = set()
        b = self.block_size
        start_block = left // b
        end_block = right // b
        if start_block == end_block:
            for idx in range(left, right + 1):
                seen.add(self.values[idx])
            return len(seen)
        # Left partial block
        for idx in range(left, (start_block + 1) * b):
            seen.add(self.values[idx])
        # Middle full blocks
        for blk in range(start_block + 1, end_block):
            seen.update(self.sorted_blocks[blk])
        # Right partial block
        for idx in range(end_block * b, right + 1):
            seen.add(self.values[idx])
        return len(seen)

    def sorted_block_count_leq(self, left: int, right: int, threshold: int) -> int:
        """Count elements <= threshold in [left, right] via sorted-block binary search."""
        from bisect import bisect_right

        if left < 0 or right >= len(self.values) or left > right:
            raise ValueError("invalid range")
        b = self.block_size
        start_block = left // b
        end_block = right // b
        count = 0
        if start_block == end_block:
            for idx in range(left, right + 1):
                if self.values[idx] <= threshold:
                    count += 1
            return count
        for idx in range(left, (start_block + 1) * b):
            if self.values[idx] <= threshold:
                count += 1
        for blk in range(start_block + 1, end_block):
            count += bisect_right(self.sorted_blocks[blk], threshold)
        for idx in range(end_block * b, right + 1):
            if self.values[idx] <= threshold:
                count += 1
        return count

    def mo_counts(self, queries: list[tuple[int, int]]) -> list[int]:
        """Answer a batch of (left, right) distinct queries using Mo's Hilbert/snake order."""
        self.movements = 0

        def block(query: tuple[int, int]) -> int:
            return query[0] // self.block_size

        ordered = sorted(
            enumerate(queries),
            key=lambda item: (
                block(item[1]),
                item[1][1] if (block(item[1]) % 2 == 0) else -item[1][1],
            ),
        )
        frequency: Counter[int] = Counter()
        answers = [0] * len(queries)
        current_left = 0
        current_right = -1
        distinct = 0

        def add(index: int) -> None:
            nonlocal distinct
            val = self.values[index]
            if frequency[val] == 0:
                distinct += 1
            frequency[val] += 1

        def remove(index: int) -> None:
            nonlocal distinct
            val = self.values[index]
            frequency[val] -= 1
            if frequency[val] == 0:
                distinct -= 1

        for original_index, (left, right) in ordered:
            while current_left > left:
                current_left -= 1
                add(current_left)
                self.movements += 1
            while current_right < right:
                current_right += 1
                add(current_right)
                self.movements += 1
            while current_left < left:
                remove(current_left)
                current_left += 1
                self.movements += 1
            while current_right > right:
                remove(current_right)
                current_right -= 1
                self.movements += 1
            answers[original_index] = distinct
        return answers

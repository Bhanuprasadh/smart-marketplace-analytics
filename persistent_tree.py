
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Node:

    total: int
    left: Node | None = None
    right: Node | None = None


class PersistentSegmentTree:

    def __init__(self, values: list[int]):

        self.n = len(values)
        self.node_count = 0

        self._roots: list[Node | None] = [
            self._build(values, 0, self.n - 1)
            if self.n else None
        ]

    @property
    def version_count(self) -> int:
        return len(self._roots)

    def _create_node(
        self,
        total: int,
        left: Node | None = None,
        right: Node | None = None,
    ) -> Node:

        self.node_count += 1

        return Node(total, left, right)

    def _build(
        self,
        values: list[int],
        left: int,
        right: int,
    ) -> Node:

        if left == right:
            return self._create_node(values[left])

        mid = (left + right) // 2

        a = self._build(values, left, mid)
        b = self._build(values, mid + 1, right)

        return self._create_node(
            a.total + b.total, a, b
        )

    def _get_root(self, version: int) -> Node:

        if not 0 <= version < self.version_count:
            raise IndexError("Invalid version")

        root = self._roots[version]

        if root is None:
            raise IndexError("Empty tree")

        return root

    def update(
        self,
        version: int,
        index: int,
        delta: int,
    ) -> int:

        if not 0 <= index < self.n:
            raise IndexError("Invalid index")

        root = self._get_root(version)

        new_root = self._update(
            root,
            0,
            self.n - 1,
            index,
            delta,
        )

        self._roots.append(new_root)

        return self.version_count - 1

    def _update(
        self,
        node: Node,
        left: int,
        right: int,
        index: int,
        delta: int,
    ) -> Node:

        if left == right:

            return self._create_node(
                node.total + delta
            )

        mid = (left + right) // 2

        a = node.left
        b = node.right

        assert a is not None
        assert b is not None

        if index <= mid:

            a = self._update(
                a, left, mid, index, delta
            )

        else:

            b = self._update(
                b, mid + 1, right, index, delta
            )

        return self._create_node(
            a.total + b.total, a, b
        )

    def range_sum(
        self,
        version: int,
        left: int,
        right: int,
    ) -> int:

        if not 0 <= left <= right < self.n:
            raise IndexError("Invalid range")

        root = self._get_root(version)

        return self._query(
            root,
            0,
            self.n - 1,
            left,
            right,
        )

    def _query(
        self,
        node: Node,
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

        assert node.left is not None
        assert node.right is not None

        return (
            self._query(
                node.left,
                start,
                mid,
                left,
                right,
            )
            + self._query(
                node.right,
                mid + 1,
                end,
                left,
                right,
            )
        )


class FenwickTree:

    def __init__(self, values: list[int]):

        self.n = len(values)
        self.tree = [0] * (self.n + 1)

        # O(n) construction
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

        return (
            self.prefix_sum(right)
            - self.prefix_sum(left - 1)
        )


class LazySegmentTree:

    def __init__(self, values: list[int]):

        self.n = len(values)

        self.tree = [0] * (4 * self.n)
        self.lazy = [0] * (4 * self.n)

        if self.n:
            self._build(
                values, 1, 0, self.n - 1
            )

    def _build(
        self,
        values: list[int],
        node: int,
        left: int,
        right: int,
    ) -> None:

        if left == right:

            self.tree[node] = values[left]
            return

        mid = (left + right) // 2

        self._build(
            values, node * 2, left, mid
        )

        self._build(
            values, node * 2 + 1, mid + 1, right
        )

        self.tree[node] = (
            self.tree[node * 2]
            + self.tree[node * 2 + 1]
        )

    def _apply(
        self,
        node: int,
        left: int,
        right: int,
        delta: int,
    ) -> None:

        self.tree[node] += (
            right - left + 1
        ) * delta

        self.lazy[node] += delta

    def _push(
        self,
        node: int,
        left: int,
        right: int,
    ) -> None:

        delta = self.lazy[node]

        if delta == 0 or left == right:
            return

        mid = (left + right) // 2

        self._apply(
            node * 2,
            left,
            mid,
            delta,
        )

        self._apply(
            node * 2 + 1,
            mid + 1,
            right,
            delta,
        )

        self.lazy[node] = 0

    def range_add(
        self,
        left: int,
        right: int,
        delta: int,
    ) -> None:

        if not 0 <= left <= right < self.n:
            raise IndexError("Invalid range")

        self._update(
            1,
            0,
            self.n - 1,
            left,
            right,
            delta,
        )

    def _update(
        self,
        node: int,
        start: int,
        end: int,
        left: int,
        right: int,
        delta: int,
    ) -> None:

        if right < start or end < left:
            return

        if left <= start and end <= right:

            self._apply(
                node, start, end, delta
            )

            return

        self._push(node, start, end)

        mid = (start + end) // 2

        self._update(
            node * 2,
            start,
            mid,
            left,
            right,
            delta,
        )

        self._update(
            node * 2 + 1,
            mid + 1,
            end,
            left,
            right,
            delta,
        )

        self.tree[node] = (
            self.tree[node * 2]
            + self.tree[node * 2 + 1]
        )

    def range_sum(
        self,
        left: int,
        right: int,
    ) -> int:

        if not 0 <= left <= right < self.n:
            raise IndexError("Invalid range")

        return self._query(
            1,
            0,
            self.n - 1,
            left,
            right,
        )

    def _query(
        self,
        node: int,
        start: int,
        end: int,
        left: int,
        right: int,
    ) -> int:

        if right < start or end < left:
            return 0

        if left <= start and end <= right:
            return self.tree[node]

        self._push(node, start, end)

        mid = (start + end) // 2

        return (
            self._query(
                node * 2,
                start,
                mid,
                left,
                right,
            )
            + self._query(
                node * 2 + 1,
                mid + 1,
                end,
                left,
                right,
            )
        )

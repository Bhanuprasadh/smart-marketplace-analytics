
def build_suffix_array(text: str) -> list[int]:
    n = len(text)

    if n == 0:
        return []

    sa = list(range(n))
    rank = [ord(char) for char in text]

    k = 1

    while k < n:

        def key(i):
            return (
                rank[i],
                rank[i + k] if i + k < n else -1,
            )

        sa.sort(key=key)

        new_rank = [0] * n

        for i in range(1, n):

            previous = sa[i - 1]
            current = sa[i]

            new_rank[current] = (
                new_rank[previous]
                + int(key(previous) != key(current))
            )

        rank = new_rank

        if rank[sa[-1]] == n - 1:
            break

        k *= 2

    return sa


def build_lcp(
    text: str,
    sa: list[int],
) -> list[int]:

    n = len(text)

    rank = [0] * n
    lcp = [0] * n

    for i, position in enumerate(sa):
        rank[position] = i

    h = 0

    for i in range(n):

        r = rank[i]

        if r == 0:
            h = 0
            continue

        j = sa[r - 1]

        while (
            i + h < n
            and j + h < n
            and text[i + h] == text[j + h]
        ):
            h += 1

        lcp[r] = h

        if h > 0:
            h -= 1

    return lcp


class SuffixArrayIndex:

    SEPARATOR = "\x00"

    def __init__(
        self,
        descriptions: dict[int, str],
    ):

        parts = []
        self.owners: list[int | None] = []

        for product_id, description in descriptions.items():

            text = description.casefold()

            if self.SEPARATOR in text:
                raise ValueError("Reserved separator")

            parts.append(text)
            parts.append(self.SEPARATOR)

            self.owners.extend(
                [product_id] * len(text)
            )

            self.owners.append(None)

        self.text = "".join(parts)

        self.sa = build_suffix_array(self.text)

        self.lcp = build_lcp(
            self.text, self.sa
        )

    def search(self, pattern: str) -> list[int]:

        pattern = pattern.casefold()

        if not pattern or self.SEPARATOR in pattern:
            return []

        m = len(pattern)

        # Lower bound
        left = 0
        right = len(self.sa)

        while left < right:

            mid = (left + right) // 2

            position = self.sa[mid]

            prefix = self.text[
                position:position + m
            ]

            if prefix < pattern:
                left = mid + 1
            else:
                right = mid

        start = left

        # Upper bound
        right = len(self.sa)

        while left < right:

            mid = (left + right) // 2

            position = self.sa[mid]

            prefix = self.text[
                position:position + m
            ]

            if prefix <= pattern:
                left = mid + 1
            else:
                right = mid

        end = left

        matches = set()

        for i in range(start, end):

            position = self.sa[i]

            owner = self.owners[position]

            if owner is not None:
                matches.add(owner)

        return sorted(matches)


def naive_substring_search(
    descriptions: dict[int, str],
    pattern: str,
) -> list[int]:

    pattern = pattern.casefold()

    if not pattern or "\x00" in pattern:
        return []

    return sorted(
        product_id
        for product_id, description
        in descriptions.items()
        if pattern in description.casefold()
    )

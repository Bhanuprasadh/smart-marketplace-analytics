
import random
import unittest

from suffix_array import (
    build_suffix_array,
    build_lcp,
    SuffixArrayIndex,
    naive_substring_search,
)


class TestSuffixArray(unittest.TestCase):

    def setUp(self):

        self.descriptions = {
            1: "Gaming laptop with SSD",
            2: "Wireless mouse",
            3: "Lightweight laptop",
            4: "Laptop cooling stand",
        }

        self.index = SuffixArrayIndex(
            self.descriptions
        )

    def test_suffix_array(self):

        self.assertEqual(
            build_suffix_array("banana"),
            [5, 3, 1, 0, 4, 2],
        )

    def test_lcp(self):

        text = "banana"

        sa = build_suffix_array(text)

        self.assertEqual(
            build_lcp(text, sa),
            [0, 1, 3, 0, 0, 2],
        )

    def test_substring_search(self):

        self.assertEqual(
            self.index.search("laptop"),
            [1, 3, 4],
        )

    def test_case_insensitive(self):

        self.assertEqual(
            self.index.search("LAPTOP"),
            [1, 3, 4],
        )

    def test_absent_pattern(self):

        self.assertEqual(
            self.index.search("television"),
            [],
        )

    def test_empty_pattern(self):

        self.assertEqual(
            self.index.search(""),
            [],
        )

    def test_empty_catalogue(self):

        index = SuffixArrayIndex({})

        self.assertEqual(
            index.search("laptop"),
            [],
        )

    def test_document_boundary(self):

        index = SuffixArrayIndex({
            1: "laptop",
            2: "wireless",
        })

        self.assertEqual(
            index.search("topwire"),
            [],
        )

    def test_repeated_occurrences(self):

        index = SuffixArrayIndex({
            1: "banana banana",
            2: "apple",
        })

        self.assertEqual(
            index.search("ana"),
            [1],
        )

    def test_reserved_separator(self):

        with self.assertRaises(ValueError):
            SuffixArrayIndex({1: "a\x00b"})

        self.assertEqual(
            self.index.search("\x00"),
            [],
        )

    def test_randomized_oracle(self):

        rng = random.Random(42)

        descriptions = {
            i: "".join(
                rng.choices("abcd", k=30)
            )
            for i in range(100)
        }

        index = SuffixArrayIndex(descriptions)

        for _ in range(300):

            pattern = "".join(
                rng.choices(
                    "abcd",
                    k=rng.randint(1, 8),
                )
            )

            self.assertEqual(
                index.search(pattern),
                naive_substring_search(
                    descriptions, pattern
                ),
            )

    def test_randomized_suffix_and_lcp(self):

        rng = random.Random(42)

        for _ in range(50):

            text = "".join(
                rng.choices("abc", k=30)
            )

            expected = sorted(
                range(len(text)),
                key=lambda i: text[i:],
            )

            sa = build_suffix_array(text)

            self.assertEqual(sa, expected)

            expected_lcp = [0]

            for a, b in zip(sa, sa[1:]):

                h = 0

                while (
                    a + h < len(text)
                    and b + h < len(text)
                    and text[a + h] == text[b + h]
                ):
                    h += 1

                expected_lcp.append(h)

            self.assertEqual(
                build_lcp(text, sa),
                expected_lcp,
            )


if __name__ == "__main__":
    unittest.main()

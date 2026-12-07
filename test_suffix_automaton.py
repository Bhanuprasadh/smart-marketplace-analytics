
import random
import unittest

from suffix_automaton import (
    SuffixAutomaton,
    SuffixAutomatonIndex,
)

from suffix_array import (
    SuffixArrayIndex,
    naive_substring_search,
)


class TestSuffixAutomaton(unittest.TestCase):

    def test_membership(self):

        sam = SuffixAutomaton("banana")

        self.assertTrue(sam.contains("ana"))
        self.assertTrue(sam.contains("banana"))

    def test_absent_pattern(self):

        sam = SuffixAutomaton("banana")

        self.assertFalse(sam.contains("apple"))

    def test_empty_pattern(self):

        self.assertFalse(
            SuffixAutomaton("abc").contains("")
        )

    def test_empty_text(self):

        sam = SuffixAutomaton()

        self.assertFalse(sam.contains("a"))
        self.assertEqual(len(sam.states), 1)

    def test_incremental_extension(self):

        sam = SuffixAutomaton("ab")

        sam.extend("c")

        self.assertTrue(sam.contains("abc"))
        self.assertTrue(sam.contains("bc"))

    def test_clone_creation(self):

        sam = SuffixAutomaton("abb")

        self.assertEqual(sam.clone_count, 1)
        self.assertEqual(len(sam.states), 5)

        self.assertTrue(sam.contains("bb"))
        self.assertFalse(sam.contains("ba"))

    def test_distinct_substrings(self):

        sam = SuffixAutomaton("abb")

        self.assertEqual(
            sam.distinct_substrings(), 5
        )

    def test_state_bound(self):

        text = "abracadabra"

        sam = SuffixAutomaton(text)

        self.assertLessEqual(
            len(sam.states),
            2 * len(text) - 1,
        )

    def test_document_mapping(self):

        index = SuffixAutomatonIndex({
            1: "Gaming laptop",
            2: "Wireless mouse",
            3: "Portable laptop",
        })

        self.assertEqual(
            index.search("LAPTOP"),
            [1, 3],
        )

    def test_document_boundary(self):

        index = SuffixAutomatonIndex({
            1: "laptop",
            2: "wireless",
        })

        self.assertEqual(
            index.search("topwire"), []
        )

    def test_empty_catalogue(self):

        index = SuffixAutomatonIndex({})

        self.assertEqual(index.search("abc"), [])
        self.assertEqual(index.state_count, 0)

    def test_randomized_oracle(self):

        rng = random.Random(42)

        descriptions = {
            i: "".join(
                rng.choices("abcd", k=30)
            )
            for i in range(100)
        }

        sam = SuffixAutomatonIndex(descriptions)
        sa = SuffixArrayIndex(descriptions)

        for _ in range(300):

            pattern = "".join(
                rng.choices(
                    "abcd",
                    k=rng.randint(1, 8),
                )
            )

            expected = naive_substring_search(
                descriptions, pattern
            )

            self.assertEqual(
                sam.search(pattern), expected
            )

            self.assertEqual(
                sam.search(pattern),
                sa.search(pattern),
            )

    def test_randomized_distinct_substrings(self):

        rng = random.Random(42)

        for _ in range(50):

            text = "".join(
                rng.choices("abc", k=20)
            )

            expected = {
                text[i:j]
                for i in range(len(text))
                for j in range(i + 1, len(text) + 1)
            }

            sam = SuffixAutomaton(text)

            self.assertEqual(
                sam.distinct_substrings(),
                len(expected),
            )


if __name__ == "__main__":
    unittest.main()

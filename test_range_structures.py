
import random
import unittest

from range_structures import (
    FenwickTree,
    LazySegmentTree,
)


class TestFenwickTree(unittest.TestCase):

    def setUp(self):

        self.values = [
            10, 20, 15, 30,
            25, 40, 35, 50,
        ]

        self.tree = FenwickTree(self.values)

    def test_prefix_sum(self):

        self.assertEqual(
            self.tree.prefix_sum(3), 75
        )

    def test_range_sum(self):

        self.assertEqual(
            self.tree.range_sum(2, 5), 110
        )

    def test_point_update(self):

        self.tree.update(2, 10)

        self.assertEqual(
            self.tree.range_sum(2, 5), 120
        )

    def test_full_range(self):

        self.assertEqual(
            self.tree.range_sum(0, 7), 225
        )

    def test_single_element(self):

        self.assertEqual(
            self.tree.range_sum(3, 3), 30
        )

    def test_empty_tree(self):

        tree = FenwickTree([])

        self.assertEqual(
            tree.prefix_sum(-1), 0
        )

        with self.assertRaises(IndexError):
            tree.range_sum(0, 0)

    def test_invalid_index(self):

        with self.assertRaises(IndexError):
            self.tree.update(-1, 10)

        with self.assertRaises(IndexError):
            self.tree.update(8, 10)

        with self.assertRaises(IndexError):
            self.tree.range_sum(5, 2)

    def test_randomized_oracle(self):

        rng = random.Random(42)

        values = [
            rng.randint(0, 100)
            for _ in range(100)
        ]

        tree = FenwickTree(values)

        for _ in range(500):

            if rng.random() < 0.5:

                index = rng.randrange(len(values))
                delta = rng.randint(-10, 10)

                values[index] += delta

                tree.update(index, delta)

            else:

                left = rng.randrange(len(values))

                right = rng.randrange(
                    left, len(values)
                )

                self.assertEqual(
                    tree.range_sum(left, right),
                    sum(values[left:right + 1]),
                )


class TestLazySegmentTree(unittest.TestCase):

    def setUp(self):

        self.values = [
            10, 20, 15, 30,
            25, 40, 35, 50,
        ]

        self.tree = LazySegmentTree(self.values)

    def test_range_sum(self):

        self.assertEqual(
            self.tree.range_sum(2, 5), 110
        )

    def test_range_add(self):

        self.tree.range_add(0, 3, 10)

        self.assertEqual(
            self.tree.range_sum(0, 3), 115
        )

        self.assertEqual(
            self.tree.range_sum(0, 7), 265
        )

    def test_overlapping_updates(self):

        self.tree.range_add(0, 3, 10)
        self.tree.range_add(2, 5, 5)

        self.assertEqual(
            self.tree.range_sum(0, 7), 285
        )

        self.assertEqual(
            self.tree.range_sum(2, 3), 75
        )

    def test_full_range_update(self):

        self.tree.range_add(0, 7, 5)

        self.assertEqual(
            self.tree.range_sum(0, 7), 265
        )

    def test_single_element(self):

        self.tree.range_add(3, 3, 10)

        self.assertEqual(
            self.tree.range_sum(3, 3), 40
        )

    def test_empty_tree(self):

        tree = LazySegmentTree([])

        with self.assertRaises(IndexError):
            tree.range_sum(0, 0)

        with self.assertRaises(IndexError):
            tree.range_add(0, 0, 10)

    def test_invalid_range(self):

        with self.assertRaises(IndexError):
            self.tree.range_add(-1, 3, 10)

        with self.assertRaises(IndexError):
            self.tree.range_sum(0, 8)

        with self.assertRaises(IndexError):
            self.tree.range_sum(5, 2)

    def test_randomized_oracle(self):

        rng = random.Random(42)

        values = [
            rng.randint(0, 100)
            for _ in range(100)
        ]

        tree = LazySegmentTree(values)

        for _ in range(500):

            left = rng.randrange(len(values))

            right = rng.randrange(
                left, len(values)
            )

            if rng.random() < 0.5:

                delta = rng.randint(-10, 10)

                tree.range_add(
                    left, right, delta
                )

                for i in range(left, right + 1):
                    values[i] += delta

            else:

                self.assertEqual(
                    tree.range_sum(left, right),
                    sum(values[left:right + 1]),
                )


if __name__ == "__main__":
    unittest.main()

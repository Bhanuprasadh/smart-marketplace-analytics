
import random
import unittest

from persistent_tree import PersistentSegmentTree


class TestPersistentSegmentTree(unittest.TestCase):

    def setUp(self):

        self.tree = PersistentSegmentTree(
            [10, 20, 30, 40]
        )

    def test_initial_version(self):

        self.assertEqual(
            self.tree.version_count, 1
        )

        self.assertEqual(
            self.tree.range_sum(0, 0, 3), 100
        )

    def test_point_update(self):

        v1 = self.tree.update(0, 1, 5)

        self.assertEqual(v1, 1)

        self.assertEqual(
            self.tree.range_sum(v1, 0, 3), 105
        )

    def test_historical_versions(self):

        v1 = self.tree.update(0, 1, 5)
        v2 = self.tree.update(v1, 2, -10)

        self.assertEqual(
            self.tree.range_sum(0, 0, 3), 100
        )

        self.assertEqual(
            self.tree.range_sum(v1, 0, 3), 105
        )

        self.assertEqual(
            self.tree.range_sum(v2, 0, 3), 95
        )

    def test_branching_versions(self):

        v1 = self.tree.update(0, 1, 5)
        v2 = self.tree.update(0, 3, 10)

        self.assertEqual(
            self.tree.range_sum(v1, 0, 3), 105
        )

        self.assertEqual(
            self.tree.range_sum(v2, 0, 3), 110
        )

        self.assertEqual(
            self.tree.range_sum(0, 0, 3), 100
        )

    def test_range_query(self):

        self.assertEqual(
            self.tree.range_sum(0, 1, 2), 50
        )

    def test_node_growth(self):

        self.assertEqual(self.tree.node_count, 7)

        self.tree.update(0, 1, 5)

        self.assertEqual(self.tree.node_count, 10)

    def test_structural_sharing(self):

        v1 = self.tree.update(0, 1, 5)

        old_root = self.tree._get_root(0)
        new_root = self.tree._get_root(v1)

        self.assertIs(
            old_root.right, new_root.right
        )

        self.assertIsNot(
            old_root.left, new_root.left
        )

    def test_empty_tree(self):

        tree = PersistentSegmentTree([])

        with self.assertRaises(IndexError):
            tree.range_sum(0, 0, 0)

        with self.assertRaises(IndexError):
            tree.update(0, 0, 10)

    def test_invalid_arguments(self):

        with self.assertRaises(IndexError):
            self.tree.update(10, 1, 5)

        with self.assertRaises(IndexError):
            self.tree.update(0, 4, 5)

        with self.assertRaises(IndexError):
            self.tree.range_sum(0, 3, 1)

        with self.assertRaises(IndexError):
            self.tree.range_sum(-1, 0, 3)

    def test_randomized_oracle(self):

        rng = random.Random(42)

        values = [
            rng.randint(0, 100)
            for _ in range(64)
        ]

        tree = PersistentSegmentTree(values)

        snapshots = [values.copy()]

        for _ in range(300):

            parent = rng.randrange(len(snapshots))

            index = rng.randrange(len(values))

            delta = rng.randint(-10, 10)

            snapshot = snapshots[parent].copy()

            snapshot[index] += delta

            snapshots.append(snapshot)

            version = tree.update(
                parent, index, delta
            )

            self.assertEqual(
                version, len(snapshots) - 1
            )

            for _ in range(5):

                v = rng.randrange(len(snapshots))

                left = rng.randrange(len(values))

                right = rng.randrange(
                    left, len(values)
                )

                self.assertEqual(
                    tree.range_sum(v, left, right),
                    sum(snapshots[v][left:right + 1]),
                )


if __name__ == "__main__":
    unittest.main()

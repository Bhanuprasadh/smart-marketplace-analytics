
import unittest
from pathlib import Path

from algorithms import DynamicBuffer

from algorithms import (
    Product,
    load_products,
    linear_search,
    sequential_access,
    indirect_access,
)
from algorithms import (
    fingerprint,
    naive_duplicates,
    fingerprint_duplicates,
)






class TestLinearSearch(unittest.TestCase):

    def setUp(self):
        self.products_file = (
            Path(__file__).resolve().parent
            / "data"
            / "products_20.csv"
        )

    def test_correct_results(self):
        products = load_products(str(self.products_file))

        expected = [
            p["id"]
            for p in products
            if p["category"] == "Electronics/Laptops"
            and p["price"] <= 60000
            and p["stock"] > 0
        ]

        results, operations = linear_search(products, 60000)

        self.assertEqual(
            [p["id"] for p in results],
            expected,
        )
        self.assertEqual(operations, 20)

    def test_empty_catalogue(self):
        results, operations = linear_search([], 60000)

        self.assertEqual(results, [])
        self.assertEqual(operations, 0)

    def test_no_matches(self):
        products = load_products(str(self.products_file))

        results, operations = linear_search(
            products,
            max_price=0,
        )

        self.assertEqual(results, [])
        self.assertEqual(operations, 20)


class TestHardwareAccess(unittest.TestCase):

    def setUp(self):
        self.products: list[Product] = [
            {
                "id": i,
                "title": f"Product {i}",
                "description": "Test product",
                "category": "Electronics/Laptops",
                "price": price,
                "stock": 10,
                "version": 1,
            }
            for i, price in enumerate(
                [100, 200, 300],
                start=1,
            )
        ]

    def test_same_result(self):
        indices = [2, 0, 1]

        sequential = sequential_access(self.products)
        indirect = indirect_access(self.products, indices)

        self.assertEqual(sequential, indirect)
        self.assertEqual(sequential, 600)

    def test_empty_input(self):
        self.assertEqual(sequential_access([]), 0)
        self.assertEqual(indirect_access([], []), 0)




    
class TestDynamicBuffer(unittest.TestCase):

    def test_append(self):
        buffer = DynamicBuffer()

        for i in range(10):
            buffer.append(i)

        self.assertEqual(buffer.size, 10)
        self.assertEqual(buffer.capacity, 16)
        self.assertEqual(buffer.data[:10], list(range(10)))

    def test_copy_count(self):
        buffer = DynamicBuffer()

        for i in range(8):
            buffer.append(i)

        self.assertEqual(buffer.total_copies, 7)
        self.assertEqual(buffer.capacity, 8)

    def test_empty_buffer(self):
        buffer = DynamicBuffer()

        self.assertEqual(buffer.size, 0)
        self.assertEqual(buffer.capacity, 1)
        self.assertEqual(buffer.total_copies, 0)



    
class TestFingerprints(unittest.TestCase):

    def test_fingerprint_consistency(self):
        self.assertEqual(
            fingerprint("Laptop"),
            fingerprint("Laptop"),
        )

    def test_fingerprint_width(self):
        for bits in [1, 4, 8, 16, 64, 256]:
            value = fingerprint("Laptop", bits)

            self.assertGreaterEqual(value, 0)
            self.assertLess(value, 2 ** bits)

    def test_duplicate_detection(self):
        descriptions = [
            "Laptop",
            "Phone",
            "Laptop",
            "Mouse",
            "Phone",
            "Laptop",
        ]

        expected, _ = naive_duplicates(descriptions)

        actual, _, _ = fingerprint_duplicates(
            descriptions
        )

        self.assertEqual(expected, 4)
        self.assertEqual(actual, expected)

    def test_collision_handling(self):
        descriptions = [
            "Laptop",
            "Phone",
            "Mouse",
            "Laptop",
        ]

        expected, _ = naive_duplicates(descriptions)

        actual, _, collisions = fingerprint_duplicates(
            descriptions,
            bits=1,
        )

        self.assertEqual(actual, expected)
        self.assertGreater(collisions, 0)

    def test_empty_descriptions(self):
        self.assertEqual(
            naive_duplicates([]),
            (0, 0),
        )

        self.assertEqual(
            fingerprint_duplicates([]),
            (0, 0, 0),
        )

    def test_invalid_fingerprint_width(self):
        for bits in [0, -1, 257]:
            with self.assertRaises(ValueError):
                fingerprint("Laptop", bits)




if __name__ == "__main__":
    unittest.main()

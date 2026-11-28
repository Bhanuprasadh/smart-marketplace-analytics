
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

from algorithms import (
    build_category_index,
    indexed_search,
)
from batch_benchmark import percentile, generate_queries
from optimization import generate_products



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



class TestIndexedSearch(unittest.TestCase):

    def setUp(self):

        products_file = (
            Path(__file__).resolve().parent
            / "data"
            / "products_20.csv"
        )

        self.products = load_products(str(products_file))

        self.index = build_category_index(self.products)

    def test_index_construction(self):

        total = sum(
            len(products)
            for products in self.index.values()
        )

        self.assertEqual(total, len(self.products))

        for category, products in self.index.items():

            for product in products:
                self.assertEqual(
                    product["category"],
                    category,
                )

    def test_search_correctness(self):

        for category in self.index:

            for max_price in [0, 30000, 60000, 100000]:

                expected, _ = linear_search(
                    self.products,
                    max_price,
                    category,
                )

                actual, _ = indexed_search(
                    self.index,
                    max_price,
                    category,
                )

                self.assertEqual(actual, expected)

    def test_empty_index(self):

        index = build_category_index([])

        self.assertEqual(index, {})

        self.assertEqual(
            indexed_search(index, 60000),
            ([], 0),
        )

    def test_unknown_category(self):

        results, operations = indexed_search(
            self.index,
            60000,
            "Unknown Category",
        )

        self.assertEqual(results, [])
        self.assertEqual(operations, 0)

    def test_operation_reduction(self):

        for category in self.index:

            _, baseline_operations = linear_search(
                self.products,
                60000,
                category,
            )

            _, optimized_operations = indexed_search(
                self.index,
                60000,
                category,
            )

            self.assertEqual(
                optimized_operations,
                len(self.index[category]),
            )

            self.assertLessEqual(
                optimized_operations,
                baseline_operations,
            )


class TestBatchSearch(unittest.TestCase):

    def test_percentile(self):

        values = [1.0, 2.0, 3.0, 4.0, 5.0]

        self.assertEqual(
            percentile(values, 0.95),
            5.0,
        )

        self.assertEqual(
            percentile(values, 0.50),
            3.0,
        )

    def test_empty_percentile(self):

        self.assertEqual(
            percentile([], 0.95),
            0.0,
        )

    def test_query_generation(self):

        queries = generate_queries(100)

        self.assertEqual(len(queries), 100)

        self.assertEqual(
            queries,
            generate_queries(100),
        )

        for category, max_price in queries:

            self.assertTrue(category)

            self.assertGreaterEqual(max_price, 10000)

            self.assertLessEqual(max_price, 100000)

    def test_batch_correctness(self):

        products = generate_products(1000)

        index = build_category_index(products)

        queries = generate_queries(100)

        for category, max_price in queries:

            expected, _ = linear_search(
                products,
                max_price,
                category,
            )

            actual, _ = indexed_search(
                index,
                max_price,
                category,
            )

            self.assertEqual(actual, expected)

    def test_batch_operation_reduction(self):

        products = generate_products(1000)

        index = build_category_index(products)

        queries = generate_queries(100)

        baseline_operations = 0
        optimized_operations = 0

        for category, max_price in queries:

            _, baseline_count = linear_search(
                products,
                max_price,
                category,
            )

            _, optimized_count = indexed_search(
                index,
                max_price,
                category,
            )

            baseline_operations += baseline_count

            optimized_operations += optimized_count

        self.assertEqual(
            baseline_operations,
            100000,
        )

        self.assertLess(
            optimized_operations,
            baseline_operations,
        )




if __name__ == "__main__":
    unittest.main()

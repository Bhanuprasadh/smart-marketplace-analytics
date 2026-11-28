
import csv
from typing import TypedDict
import hashlib

class Product(TypedDict):
    id: int
    title: str
    description: str
    category: str
    price: int
    stock: int
    version: int


def load_products(filename: str) -> list[Product]:
    products: list[Product] = []

    with open(filename, newline="") as file:
        for row in csv.DictReader(file):
            products.append({
                "id": int(row["id"]),
                "title": row["title"],
                "description": row["description"],
                "category": row["category"],
                "price": int(row["price"]),
                "stock": int(row["stock"]),
                "version": int(row["version"]),
            })

    return products


def linear_search(
    products: list[Product],
    max_price: int,
    category: str = "Electronics/Laptops",
) -> tuple[list[Product], int]:

    results: list[Product] = []
    operations = 0

    for product in products:
        operations += 1

        if (
            product["category"] == category
            and product["price"] <= max_price
            and product["stock"] > 0
        ):
            results.append(product)

    return results, operations



def sequential_access(products: list[Product]) -> int:
    """Sum product prices in sequential order."""
    total = 0

    for product in products:
        total += product["price"]

    return total


def indirect_access(
    products: list[Product],
    indices: list[int],
) -> int:
    """Sum product prices using shuffled indices."""
    total = 0

    for index in indices:
        total += products[index]["price"]

    return total




class DynamicBuffer:
    def __init__(self):
        self.capacity = 1
        self.data = [None] * self.capacity
        self.size = 0
        self.total_copies = 0

    def append(self, item):
        copies = 0

        if self.size == self.capacity:
            self.capacity *= 2
            new_data = [None] * self.capacity

            for i in range(self.size):
                new_data[i] = self.data[i]
                copies += 1

            self.data = new_data

        self.data[self.size] = item
        self.size += 1
        self.total_copies += copies

        return copies



def fingerprint(text: str, bits: int = 64) -> int:
    if not 1 <= bits <= 256:
        raise ValueError("bits must be between 1 and 256")

    digest = hashlib.sha256(text.encode("utf-8")).digest()
    value = int.from_bytes(digest, byteorder="big")

    return value & ((1 << bits) - 1)


def naive_duplicates(
    descriptions: list[str],
) -> tuple[int, int]:

    duplicates = 0
    comparisons = 0

    for i in range(len(descriptions)):
        for j in range(i):
            comparisons += 1

            if descriptions[i] == descriptions[j]:
                duplicates += 1

    return duplicates, comparisons


def fingerprint_duplicates(
    descriptions: list[str],
    bits: int = 64,
) -> tuple[int, int, int]:

    buckets: dict[int, list[tuple[str, int]]] = {}

    duplicates = 0
    comparisons = 0
    collisions = 0

    for text in descriptions:
        key = fingerprint(text, bits)
        bucket = buckets.setdefault(key, [])

        for i, (original, count) in enumerate(bucket):
            comparisons += 1

            if original == text:
                duplicates += count
                bucket[i] = (original, count + 1)
                break

            collisions += 1

        else:
            bucket.append((text, 1))

    return duplicates, comparisons, collisions




def build_category_index(
    products: list[Product],
) -> dict[str, list[Product]]:

    index: dict[str, list[Product]] = {}

    for product in products:
        category = product["category"]

        index.setdefault(category, []).append(product)

    return index


def indexed_search(
    index: dict[str, list[Product]],
    max_price: int,
    category: str = "Electronics/Laptops",
) -> tuple[list[Product], int]:

    results: list[Product] = []
    operations = 0

    candidates = index.get(category, [])

    for product in candidates:
        operations += 1

        if (
            product["price"] <= max_price
            and product["stock"] > 0
        ):
            results.append(product)

    return results, operations

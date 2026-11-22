
import csv
import random
from pathlib import Path

random.seed(42)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

CATEGORIES = [
    ("Electronics/Laptops", "Laptop"),
    ("Electronics/Phones", "Phone"),
    ("Electronics/Accessories", "Accessory"),
    ("Home/Furniture", "Chair"),
]


def generate_products(count, filename):
    with open(DATA_DIR / filename, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "id", "title", "description",
            "category", "price", "stock", "version"
        ])

        for i in range(1, count + 1):
            category, name = CATEGORIES[(i - 1) % len(CATEGORIES)]

            writer.writerow([
                i,
                f"{name} {i}",
                f"Quality {name.lower()} for everyday use",
                category,
                random.randint(10000, 100000),
                random.randint(0, 20),
                1
            ])


generate_products(20, "products_20.csv")
generate_products(1000, "products_1000.csv")

print("Successfully generated 20 and 1000 products!")

"""Generate deterministic marketplace datasets for all 6 modules (Sessions 1-36)."""

from __future__ import annotations

import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

LAPTOP_VARIANTS = [
    ("Ultrabook Programming", "Lightweight laptop for programming with 16GB RAM, SSD, matte display", "LP"),
    ("Developer ProBook", "Slim portable laptop built for coding, compiling and travel battery life", "LP"),
    ("Creator Studio", "High-performance laptop with dedicated GPU and colour-accurate screen", "LP"),
    ("Campus Essential", "Budget everyday laptop for notes, browser research and office suite", "LP"),
    ("Workstation Heavy", "Desktop replacement laptop with dual fans and workstation graphics", "LP"),
]

PHONE_VARIANTS = [
    ("Compact 5G Smartphone", "Lightweight smartphone with OLED screen, dual SIM and fast charging", "PH"),
    ("Camera Flagship", "Pro photography phone with optical zoom and 256GB storage", "PH"),
    ("Battery Endurance", "Long-lasting mobile phone with 6000mAh battery for travel", "PH"),
    ("Budget Daily Phone", "Reliable entry smartphone for messaging, UPI and daily calls", "PH"),
]

ACCESSORY_VARIANTS = [
    ("Mechanical Keyboard Kit", "Compact wireless mechanical keyboard and precision mouse accessory", "AC"),
    ("USB-C Docking Hub", "Multiport USB-C hub with HDMI, ethernet and 100W power delivery", "AC"),
    ("Laptop Sleeve Stand", "Foldable aluminium laptop stand and padded travel sleeve", "AC"),
    ("Noise Cancelling Headset", "Bluetooth headset with clear mic for remote developer calls", "AC"),
]

CHAIR_VARIANTS = [
    ("Ergonomic Mesh Chair", "Breathable mesh office chair with adjustable lumbar support for coding", "CH"),
    ("Executive Study Chair", "Padded high-back desk chair with tilt lock and armrests", "CH"),
    ("Compact Task Stool", "Space-saving home study chair with smooth rolling casters", "CH"),
]

CATEGORY_TEMPLATES = [
    ("Electronics/Laptops", LAPTOP_VARIANTS),
    ("Electronics/Phones", PHONE_VARIANTS),
    ("Electronics/Accessories", ACCESSORY_VARIANTS),
    ("Home/Furniture", CHAIR_VARIANTS),
]


def _build_products(count: int, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []

    for i in range(1, count + 1):
        category, variants = CATEGORY_TEMPLATES[(i - 1) % len(CATEGORY_TEMPLATES)]
        variant_idx = ((i - 1) // len(CATEGORY_TEMPLATES)) % len(variants)
        short_name, base_desc, code_prefix = variants[variant_idx]
        model_code = f"{code_prefix}-{100 + i}"

        if category == "Electronics/Laptops":
            if variant_idx in (0, 1):
                price = rng.randint(36000, 59500)
            elif variant_idx == 3:
                price = rng.randint(28000, 48000)
            else:
                price = rng.randint(62000, 99000)
        elif category == "Electronics/Phones":
            price = rng.randint(12000, 78000)
        elif category == "Electronics/Accessories":
            price = rng.randint(1500, 18000)
        else:
            price = rng.randint(8000, 42000)

        # Ensure product 1 is always an in-stock lightweight laptop under INR 60,000
        if i == 1:
            short_name = "AeroDev 14"
            base_desc = "Lightweight laptop for programming with 16GB RAM and NVMe SSD"
            price = 54990
            stock = 5
            title = short_name
            description = f"{base_desc}, model {code_prefix}-{100 + i}"
            rows.append(
                {
                    "id": i,
                    "title": title,
                    "description": description,
                    "category": category,
                    "price": price,
                    "stock": stock,
                    "version": 1,
                }
            )
            continue
        elif i == 2:
            stock = 8
        else:
            stock = rng.randint(0, 20)
            if i <= 20 and stock == 0:
                stock = 3

        # Inject realistic near-duplicate seller edits in the 1000-product catalogue
        if count >= 100 and i == 101:
            title = "AeroDev 14 Edition"
            description = "Lightweight laptop for programming with 16GB RAM, NVMe SSD, model LP-101"
            category = "Electronics/Laptops"
            price = 55200
            stock = 4
        elif count >= 100 and i == 105:
            title = "Compact 5G Smartphone Plus"
            description = "Lightweight smartphone with OLED screen, dual SIM and fast charging, model PH-102"
            category = "Electronics/Phones"
            price = 26500
            stock = 9
        elif count >= 100 and i == 109:
            title = "Ergonomic Mesh Chair Pro"
            description = "Breathable mesh office chair with adjustable lumbar support for coding, model CH-104"
            category = "Home/Furniture"
            price = 18500
            stock = 7
        else:
            title = f"{short_name} {i}"
            description = f"{base_desc}, model {model_code}"

        rows.append(
            {
                "id": i,
                "title": title,
                "description": description,
                "category": category,
                "price": price,
                "stock": stock,
                "version": 1,
            }
        )
    return rows


def write_products(count: int, filename: str) -> list[dict]:
    rows = _build_products(count)
    with (DATA_DIR / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["id", "title", "description", "category", "price", "stock", "version"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_events(count: int = 600, seed: int = 42) -> None:
    """Write seeded search/view/purchase events with burst, duplicates, late events and drift."""
    rng = random.Random(seed)
    rows: list[dict] = []

    early_queries = [
        ("lightweight laptop for programming", "Electronics/Laptops"),
        ("laptop", "Electronics/Laptops"),
        ("portable computer", "Electronics/Laptops"),
        ("ergonomic chair", "Home/Furniture"),
    ]
    shifted_queries = [
        ("5g smartphone", "Electronics/Phones"),
        ("compact phone", "Electronics/Phones"),
        ("usb-c docking hub", "Electronics/Accessories"),
        ("wireless headset", "Electronics/Accessories"),
    ]

    for ts in range(1, count + 1):
        if ts <= count // 2:
            query, cat = rng.choices(early_queries, weights=[4, 3, 2, 1])[0]
        else:
            # Planted demand shift in the second half toward phones & accessories
            query, cat = rng.choices(shifted_queries, weights=[5, 3, 2, 2])[0]

        event_type = rng.choices(["search", "view", "purchase"], weights=[5, 4, 1])[0]
        user = f"anon-{rng.randint(1, 140):03d}"
        pid = rng.randint(1, 1000)
        row = {
            "timestamp": ts,
            "event_type": event_type,
            "anonymous_user": user,
            "product_id": pid,
            "query": query if event_type == "search" else "",
            "category": cat,
        }
        rows.append(row)

        # Inject controlled duplicate replay events and burst timestamps
        if ts in (50, 120, 240, 360, 480):
            rows.append(dict(row))
        if 310 <= ts <= 320:
            burst = dict(row)
            burst["anonymous_user"] = f"anon-{rng.randint(1, 25):03d}"
            burst["event_type"] = "search"
            burst["query"] = "5g smartphone"
            rows.append(burst)

    # Inject controlled out-of-order / late events
    rows.append(
        {
            "timestamp": 120,
            "event_type": "view",
            "anonymous_user": "anon-099",
            "product_id": 1,
            "query": "",
            "category": "Electronics/Laptops",
        }
    )
    rows.append(
        {
            "timestamp": -5,
            "event_type": "search",
            "anonymous_user": "anon-077",
            "product_id": 2,
            "query": "invalid late event",
            "category": "Electronics/Phones",
        }
    )

    with (DATA_DIR / "events.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["timestamp", "event_type", "anonymous_user", "product_id", "query", "category"],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_judged_queries(products: list[dict]) -> None:
    """Write held-out and development judged queries covering lexical, paraphrase, and model-code cases."""
    by_id = {p["id"]: p for p in products}
    laptop_prog_ids = [
        p["id"]
        for p in products
        if p["category"] == "Electronics/Laptops"
        and ("programming" in p["description"].lower() or "coding" in p["description"].lower())
        and p["price"] <= 60000
        and p["stock"] > 0
    ]
    if 1 not in laptop_prog_ids:
        laptop_prog_ids = [1] + laptop_prog_ids

    notebook_ids = [
        p["id"]
        for p in products
        if p["category"] == "Electronics/Laptops"
    ]

    phone_ids = [
        p["id"]
        for p in products
        if p["category"] == "Electronics/Phones"
        and "5g" in f"{p['title']} {p['description']}".lower()
    ]

    chair_ids = [
        p["id"]
        for p in products
        if p["category"] == "Home/Furniture" and "lumbar" in p["description"].lower()
    ]

    model_ids = [1] if 1 in by_id else []
    dock_ids = [
        p["id"]
        for p in products
        if p["category"] == "Electronics/Accessories" and "docking" in p["title"].lower()
    ]

    judgments = [
        {
            "query": "lightweight laptop for programming",
            "category": "Electronics/Laptops",
            "max_price": "60000",
            "relevant_ids": ",".join(str(x) for x in laptop_prog_ids),
            "graded_relevance": ";".join(
                f"{x}:{3 if 'programming' in by_id[x]['description'].lower() else 2}"
                for x in laptop_prog_ids
            ),
        },
        {
            "query": "notebook computer",
            "category": "",
            "max_price": "",
            "relevant_ids": ",".join(str(x) for x in notebook_ids),
            "graded_relevance": ";".join(f"{x}:2" for x in notebook_ids),
        },
        {
            "query": "LP-101",
            "category": "",
            "max_price": "",
            "relevant_ids": ",".join(str(x) for x in model_ids),
            "graded_relevance": ";".join(f"{x}:3" for x in model_ids),
        },
        {
            "query": "5g smartphone",
            "category": "Electronics/Phones",
            "max_price": "",
            "relevant_ids": ",".join(str(x) for x in phone_ids),
            "graded_relevance": ";".join(f"{x}:2" for x in phone_ids),
        },
        {
            "query": "ergonomic desk seat with lumbar support",
            "category": "Home/Furniture",
            "max_price": "",
            "relevant_ids": ",".join(str(x) for x in chair_ids),
            "graded_relevance": ";".join(f"{x}:2" for x in chair_ids),
        },
        {
            "query": "usb-c hub",
            "category": "Electronics/Accessories",
            "max_price": "",
            "relevant_ids": ",".join(str(x) for x in dock_ids),
            "graded_relevance": ";".join(f"{x}:2" for x in dock_ids),
        },
    ]

    with (DATA_DIR / "judged_queries.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["query", "category", "max_price", "relevant_ids", "graded_relevance"],
        )
        writer.writeheader()
        writer.writerows(judgments)


def write_duplicate_labels() -> None:
    """Write labelled near-duplicate and non-duplicate pairs matching products_1000.csv."""
    rows = [
        {"left_id": "1", "right_id": "101", "duplicate": "true"},
        {"left_id": "2", "right_id": "105", "duplicate": "true"},
        {"left_id": "4", "right_id": "109", "duplicate": "true"},
        {"left_id": "1", "right_id": "2", "duplicate": "false"},
        {"left_id": "4", "right_id": "5", "duplicate": "false"},
        {"left_id": "3", "right_id": "4", "duplicate": "false"},
    ]
    with (DATA_DIR / "duplicate_labels.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["left_id", "right_id", "duplicate"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    write_products(20, "products_20.csv")
    products_1000 = write_products(1000, "products_1000.csv")
    write_events(600)
    write_judged_queries(products_1000)
    write_duplicate_labels()
    print("Generated products_20.csv, products_1000.csv, events.csv, judged_queries.csv, and duplicate_labels.csv.")


if __name__ == "__main__":
    main()

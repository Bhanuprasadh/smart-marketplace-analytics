"""Core domain models and catalogue loading/versioning helpers."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict


class Product(TypedDict):
    id: int
    title: str
    description: str
    category: str
    price: int
    stock: int
    version: int


@dataclass(frozen=True, slots=True)
class Event:
    timestamp: int
    event_type: str
    anonymous_user: str
    product_id: int | None = None
    query: str = ""
    category: str = ""


@dataclass(frozen=True, slots=True)
class JudgedQuery:
    query: str
    category: str | None
    max_price: int | None
    relevant_ids: list[int]
    graded_relevance: dict[int, int]


def load_products(filename: str | Path) -> list[Product]:
    """Load product records from a CSV file."""
    products: list[Product] = []
    with Path(filename).open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            products.append(
                {
                    "id": int(row["id"]),
                    "title": row["title"],
                    "description": row["description"],
                    "category": row["category"],
                    "price": int(row["price"]),
                    "stock": int(row["stock"]),
                    "version": int(row["version"]),
                }
            )
    return products


def load_events(filename: str | Path) -> list[Event]:
    """Load timestamped anonymous user events from CSV."""
    events: list[Event] = []
    with Path(filename).open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            raw_pid = row.get("product_id", "")
            events.append(
                Event(
                    timestamp=int(row["timestamp"]),
                    event_type=row["event_type"],
                    anonymous_user=row["anonymous_user"],
                    product_id=int(raw_pid) if raw_pid else None,
                    query=row.get("query", ""),
                    category=row.get("category", ""),
                )
            )
    return events


def load_judged_queries(filename: str | Path) -> list[JudgedQuery]:
    """Load judged evaluation queries from CSV."""
    judgments: list[JudgedQuery] = []
    with Path(filename).open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            rel_ids = [int(x) for x in row["relevant_ids"].split(",") if x.strip()]
            graded: dict[int, int] = {}
            if row.get("graded_relevance"):
                for item in row["graded_relevance"].split(";"):
                    pid_s, grade_s = item.split(":")
                    graded[int(pid_s)] = int(grade_s)
            else:
                graded = {pid: 1 for pid in rel_ids}
            max_price_s = row.get("max_price", "").strip()
            cat_s = row.get("category", "").strip()
            judgments.append(
                JudgedQuery(
                    query=row["query"],
                    category=cat_s or None,
                    max_price=int(max_price_s) if max_price_s else None,
                    relevant_ids=rel_ids,
                    graded_relevance=graded,
                )
            )
    return judgments

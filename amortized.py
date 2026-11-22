
import csv
from pathlib import Path

from algorithms import DynamicBuffer


def run_experiment(n=32):
    buffer = DynamicBuffer()
    rows = []

    for i in range(n):
        copies = buffer.append(f"event_{i}")

        rows.append({
            "append": i + 1,
            "size": buffer.size,
            "capacity": buffer.capacity,
            "copies": copies,
            "total_copies": buffer.total_copies,
            "actual_cost": copies + 1,
        })

    Path("results").mkdir(exist_ok=True)

    with open("results/amortized.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    print("Appends:", n)
    print("Final capacity:", buffer.capacity)
    print("Total copies:", buffer.total_copies)
    print("Total cost:", n + buffer.total_copies)


if __name__ == "__main__":
    run_experiment()

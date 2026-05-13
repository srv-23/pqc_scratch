"""
show_model_results.py
---------------------
Option 12 — Model Results viewer.
Reads thesis result tables from ../data/model_results.json and
prints them in a clean formatted layout to the dashboard terminal.
"""

import json
import os

# Locate the JSON relative to this script's directory
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "data", "model_results.json")


def fmt(val):
    """Format a cell value for display."""
    if val is None:
        return "  —  "
    if isinstance(val, float):
        return f"{val:.3f}"
    return str(val)


def print_table(title, columns, rows, footer=None):
    # Compute column widths
    widths = [len(c) for c in columns]
    all_rows = rows + ([footer] if footer else [])
    for row in all_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(fmt(cell)))

    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    hdr = "|" + "|".join(f" {c:<{w}} " for c, w in zip(columns, widths)) + "|"

    print()
    print(f"  {title}")
    print(sep)
    print(hdr)
    print(sep)
    for row in rows:
        print("|" + "|".join(f" {fmt(v):<{w}} " for v, w in zip(row, widths)) + "|")
    if footer:
        print(sep)
        print("|" + "|".join(f" {fmt(v):<{w}} " for v, w in zip(footer, widths)) + "|")
    print(sep)


def main():
    if not os.path.exists(DATA_FILE):
        print(f"[ERROR] Results file not found: {DATA_FILE}")
        return

    with open(DATA_FILE, encoding="utf-8") as f:
        data = json.load(f)

    print("=" * 66)
    print("  MODEL RESULTS  —  PQC-IoT Sentinel Thesis Tables")
    print("=" * 66)

    # Table 5.1
    t1 = data["table_5_1"]
    print_table(
        f"{t1['title']}",
        t1["columns"],
        t1["rows"],
        footer=t1["average"],
    )

    # Table 5.2
    t2 = data["table_5_2"]
    print_table(
        f"{t2['title']}",
        t2["columns"],
        t2["rows"],
    )

    # Table 5.3
    t3 = data["table_5_3"]
    print_table(
        f"{t3['title']}",
        t3["columns"],
        t3["rows"],
    )

    print()
    print("=" * 66)
    print("  Done. All thesis result tables displayed successfully.")
    print("=" * 66)


if __name__ == "__main__":
    main()

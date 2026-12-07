"""Compute standard SUS scores from collected, complete 1-5 response rows."""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="CSV with respondent_id and Q1..Q10")
    args = parser.parse_args()
    scores: list[float] = []
    with args.csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = [f"Q{number}" for number in range(1, 11)]
        if not reader.fieldnames or not set(required).issubset(reader.fieldnames):
            raise SystemExit("CSV must have columns Q1 through Q10")
        for line, row in enumerate(reader, start=2):
            try:
                answers = [int(row[column]) for column in required]
            except (TypeError, ValueError):
                raise SystemExit(f"Incomplete or non-integer response on CSV line {line}")
            if any(value < 1 or value > 5 for value in answers):
                raise SystemExit(f"Response outside 1-5 on CSV line {line}")
            adjusted = sum(value - 1 for value in answers[::2])
            adjusted += sum(5 - value for value in answers[1::2])
            scores.append(adjusted * 2.5)
    if not scores:
        raise SystemExit("No complete response rows found; no SUS score calculated")
    print(f"n={len(scores)}")
    for index, score in enumerate(scores, start=1):
        print(f"response_{index}={score:.1f}")
    print(f"mean={statistics.fmean(scores):.1f}")


if __name__ == "__main__":
    main()

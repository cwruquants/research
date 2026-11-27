import csv
from pathlib import Path
from typing import List


def read_keywords(path: Path | str) -> List[str]:
    """A word list's non-empty cells in order, skipping comment rows that start with '#'."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        return [
            cell.strip()
            for row in csv.reader(f)
            if row and not row[0].lstrip().startswith("#")
            for cell in row
            if cell.strip()
        ]

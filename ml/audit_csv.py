import argparse
import csv
import json
from collections import Counter
from pathlib import Path

EXPECTED = ["Location", "Structure", "Hazard", "Soil", "Length", "Width", "Stories", "Area"]


def audit(csv_path: Path) -> dict:
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != EXPECTED:
            raise ValueError(f"Unexpected CSV columns: {reader.fieldnames}")
        rows = list(reader)

    missing = {k: sum(not (r[k].strip()) for r in rows) for k in EXPECTED}
    category_counts = {k: dict(sorted(Counter(r[k].strip() for r in rows).items())) for k in
                       ["Location", "Structure", "Hazard", "Soil"]}
    invalid = []
    for line, r in enumerate(rows, 2):
        try:
            length = float(r["Length"])
            width = float(r["Width"])
            stories = int(float(r["Stories"]))
            area = float(r["Area"])
            if length <= 0 or width <= 0 or stories <= 0 or area <= 0:
                raise ValueError("non-positive dimension")
            if abs(area - length * width) > 1e-8:
                raise ValueError("Area does not equal Length x Width")
        except (ValueError, KeyError) as exc:
            invalid.append({"line": line, "reason": str(exc)})

    normalized_keys = [tuple(r[k].strip().lower() for k in EXPECTED) for r in rows]
    eligible = []
    excluded_structure = Counter()
    for r in rows:
        if r["Structure"].strip().lower() not in {
            "square", "rectangle", "circular", "l-shape", "t-shape", "u-shape"
        }:
            excluded_structure[r["Structure"].strip()] += 1
            continue
        if r["Hazard"].strip().lower() not in {"horizontal", "vertical", "combined"}:
            continue
        eligible.append(r)

    base_hazards = {}
    for r in eligible:
        key = tuple(r[k].strip() for k in ["Location", "Soil", "Length", "Width", "Stories"])
        base_hazards.setdefault(key, set()).add(r["Hazard"].strip().lower())
    hazards = {"horizontal", "vertical", "combined"}
    complete = sum(
        all(hazard in found for hazard in hazards)
        for found in base_hazards.values()
    )
    eligible_base_rows = len(set(
        tuple(r[k].strip() for k in ["Location", "Soil", "Length", "Width", "Stories", "Hazard"])
        for r in eligible
    ))

    return {
        "csv_rows": len(rows),
        "columns": EXPECTED,
        "missing_values": missing,
        "category_counts": category_counts,
        "duplicate_rows": len(normalized_keys) - len(set(normalized_keys)),
        "invalid_dimensions": invalid,
        "eligible_rows_all_six_structures": len(eligible),
        "unique_base_load_case_rows": eligible_base_rows,
        "unique_base_configurations_all_shapes": len(base_hazards),
        "complete_matched_six_shape_base_sets": complete,
        "usable_note": "Matches require fixed Location, Soil, Length, Width, and Stories for all six structures and all 3 hazards.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, default=Path("ml/data/audit.json"))
    args = parser.parse_args()
    report = audit(args.csv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

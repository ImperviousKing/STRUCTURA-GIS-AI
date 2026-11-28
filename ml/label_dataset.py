import argparse
import csv
import hashlib
import inspect
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import Config, SHAPES, inside, model, outline, simulate

SHAPE_MAP = {
    "Square": "square",
    "Rectangle": "rectangle",
    "Circular": "circular",
    "L-shape": "L",
    "T-shape": "T",
    "U-shape": "U",
}
SHAPES_TO_RUN = ("square", "rectangle", "circular", "L", "T", "U")
STORY_HEIGHTS = (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5)
HAZARDS = ("Horizontal", "Vertical", "Combined")


def fingerprint():
    h = hashlib.sha256()
    for simulator_function in (Config, inside, outline, model, simulate):
        h.update(inspect.getsource(simulator_function).encode())
    h.update(json.dumps(SHAPES, separators=(",", ":")).encode())
    return h.hexdigest()


def base_id(location, soil, length, width, stories):
    raw = f"{location}|{soil}|{length}|{width}|{stories}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def candidate_id(base, shape, hazard, story_height):
    return hashlib.sha256(f"{base}|{shape}|{hazard}|{story_height}".encode()).hexdigest()[:16]


def default_output_path(smoke):
    return Path("ml/data/smoke_runs.jsonl" if smoke else "ml/data/labeled_runs.jsonl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("ml/data/simulator_cache.json"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.out is None:
        args.out = default_output_path(args.smoke)

    fp = fingerprint()
    cache = json.loads(args.cache.read_text()) if args.cache.exists() else {}
    cache_fingerprint = cache.get("__simulator_fingerprint__")
    cache_by_config = {}
    if cache_fingerprint in (None, fp):
        for result in cache.values():
            if isinstance(result, dict) and isinstance(result.get("config"), dict):
                cache_by_config[json.dumps(result["config"], sort_keys=True)] = result
    with args.csv.open(newline="", encoding="utf-8-sig") as f:
        source = list(csv.DictReader(f))

    bases = {}
    for r in source:
        hazard = r["Hazard"].strip()
        if hazard not in HAZARDS:
            continue
        try:
            length = float(r["Length"])
            width = float(r["Width"])
            stories = int(float(r["Stories"]))
            area = float(r["Area"])
        except ValueError:
            continue
        if length <= 0 or width <= 0 or stories <= 0 or area <= 0:
            continue
        if abs(area - length * width) > 1e-8:
            continue
        key = (r["Location"].strip(), r["Soil"].strip().lower(), length, width, stories)
        bases.setdefault(key, set()).add(hazard)

    complete_bases = [k for k, found in bases.items() if
                      all(hazard in found for hazard in HAZARDS)]
    if args.smoke:
        complete_bases = complete_bases[:1]

    rows = []
    failed = []
    cache_dirty = False
    new_simulations_since_checkpoint = 0
    for key in complete_bases:
        location, soil, length, width, stories = key
        bid = base_id(location, soil, length, width, stories)
        for story_height in STORY_HEIGHTS:
            for shape in SHAPES_TO_RUN:
                for hazard in HAZARDS:
                    cfg = {
                        "shape": shape,
                        "width": width,
                        "length": length,
                        "area": length * width,
                        "stories": stories,
                        "height": story_height,
                        "soil": soil,
                        "mode": hazard.lower(),
                        "pga": 0.3,
                        "vertical": 0.15,
                        "wind": 120.0,
                        "frequency": 1.0,
                        "duration": 5.0,
                        "normalize": True,
                    }
                    input_key = json.dumps(cfg, sort_keys=True)
                    cache_key = hashlib.sha256((fp + input_key).encode()).hexdigest()
                    if cache_key in cache:
                        result = cache[cache_key]
                    elif input_key in cache_by_config:
                        result = cache_by_config[input_key]
                        cache[cache_key] = result
                        cache_dirty = True
                    else:
                        try:
                            result = simulate(Config(**cfg), frames=False)
                            cache[cache_key] = result
                            cache_by_config[input_key] = result
                            cache_dirty = True
                            new_simulations_since_checkpoint += 1
                            if new_simulations_since_checkpoint >= 100:
                                cache["__simulator_fingerprint__"] = fp
                                args.cache.parent.mkdir(parents=True, exist_ok=True)
                                args.cache.write_text(json.dumps(cache))
                                cache_dirty = False
                                new_simulations_since_checkpoint = 0
                        except Exception as exc:
                            failed.append({"candidate_id": candidate_id(bid, shape, hazard, story_height),
                                           "config": cfg, "error": str(exc)})
                            continue
                    if not result["settled"]:
                        failed.append({"candidate_id": candidate_id(bid, shape, hazard, story_height),
                                       "config": cfg, "reason": "not settled"})
                        continue
                    rows.append({
                        "base_id": bid,
                        "candidate_id": candidate_id(bid, shape, hazard, story_height),
                        "location": location,
                        "soil": soil,
                        "length": length,
                        "width": width,
                        "stories": stories,
                        "story_height": story_height,
                        "area": length * width,
                        "shape": shape,
                        "load_case": hazard.lower(),
                        "target_residual_drift_pct": float(result["residual_drift"]),
                        "peak_story": result["peak_story"],
                        "residual_story": result["residual_story"],
                        "settled": True,
                        "calculation_fingerprint": fp,
                        "comparison_constraint": "same_location_soil_length_width_stories; equal-area normalization=True",
                        "cache_key": cache_key,
                    })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if cache_dirty or cache_fingerprint != fp:
        cache["__simulator_fingerprint__"] = fp
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        args.cache.write_text(json.dumps(cache))
    with args.out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    (args.out.with_suffix(".failed.json")).write_text(json.dumps(failed, indent=2))
    print(json.dumps({
        "complete_base_sets": len(complete_bases),
        "simulator_runs_requested": len(complete_bases) * len(STORY_HEIGHTS) * 18,
        "story_height_scenarios_m": STORY_HEIGHTS,
        "training_examples": len(rows),
        "failed_or_excluded": len(failed),
        "labeled_output": str(args.out),
        "calculation_fingerprint": fp,
        "target": "residual_drift (%)",
        "target_direction": "lower is better",
        "mode": "independent load cases",
    }, indent=2))


if __name__ == "__main__":
    main()

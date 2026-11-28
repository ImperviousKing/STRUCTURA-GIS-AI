import argparse
import json
import pandas as pd
import joblib

from catboost import CatBoostRegressor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--location", default="Talay")
    parser.add_argument("--soil", choices=["loam", "clay", "sand"], required=True)
    parser.add_argument("--length", type=float, required=True)
    parser.add_argument("--width", type=float, required=True)
    parser.add_argument("--stories", type=int, required=True)
    parser.add_argument("--height", type=float, default=3.0,
                        help="story height in metres (2.5 to 5.5; default: 3.0)")
    parser.add_argument("--model", choices=["selected", "catboost", "random_forest"],
                        default="selected")
    args = parser.parse_args()
    if not 2.5 <= args.height <= 5.5:
        parser.error("--height must be between 2.5 and 5.5 metres")

    with open("ml/models/training_report.json") as report_file:
        selected_model = json.load(report_file)["selected_model"]
    model_name = selected_model if args.model == "selected" else args.model
    if model_name == "catboost":
        model = CatBoostRegressor()
        model.load_model("ml/models/catboost.cbm")
    else:
        model = joblib.load("ml/models/random_forest.joblib")
    print(f"Predicted simulator residual drift using {model_name} (independent load cases)")
    print(f"Comparison constraint: fixed Location, Soil, bounding-box Length x Width, "
          f"Stories, {args.height:g} m per story; "
          "simulator equal-area normalization=True.")
    for case in ("horizontal", "vertical", "combined"):
        scores = {}
        for shape in ("square", "rectangle", "circular", "L", "T", "U"):
            row = {
                "location": args.location,
                "soil": args.soil,
                "length": args.length,
                "width": args.width,
                "stories": args.stories,
                "area": args.length * args.width,
                "story_height": args.height,
                "shape": shape,
                "load_case": case,
            }
            if model_name == "catboost":
                score = model.predict([[row[k] for k in
                                        ("location", "soil", "length", "width", "stories",
                                         "area", "story_height", "shape", "load_case")]])[0]
            else:
                score = model.predict(pd.DataFrame([row]))[0]
            scores[shape] = max(0.0, float(score))
        best = min(scores.values())
        tied = [s for s, v in scores.items() if abs(v - best) <= 0.0001]
        print(f"{case}: " + ", ".join(f"{s}={v:.3e}%" for s, v in scores.items()))
        print("  preferred: " + (" / ".join(tied)))


if __name__ == "__main__":
    main()

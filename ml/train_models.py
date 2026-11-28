import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from catboost import CatBoostRegressor


def winner(y):
    best = y.min()
    tied = set(np.where(np.isclose(y, best, rtol=0, atol=0.0001))[0])
    return tied


def evaluate_grouped(features, actual, groups, predictions):
    features = features.reset_index(drop=True)
    actual = np.asarray(actual)
    groups = np.asarray(groups)
    predictions = np.asarray(predictions)
    matched = {case: {"errors": [], "correct": [], "unique_correct": []}
               for case in ("horizontal", "vertical", "combined")}
    for base in np.unique(groups):
        for case in matched:
            heights = features.loc[features["load_case"] == case, "story_height"].unique()
            for height in heights:
                rows = np.flatnonzero(
                    (groups == base)
                    & (features["load_case"].to_numpy() == case)
                    & (features["story_height"].to_numpy() == height)
                )
                if len(rows) != 6 or features.iloc[rows]["shape"].nunique() != 6:
                    continue
                y_true, y_pred = actual[rows], predictions[rows]
                shapes = features["shape"].to_numpy()[rows]
                true_best, predicted_best = winner(y_true), winner(y_pred)
                correct = any(shapes[i] in {shapes[j] for j in true_best}
                              for i in predicted_best)
                matched[case]["errors"].extend(abs(y_true - y_pred))
                matched[case]["correct"].append(correct)
                if len(true_best) == 1:
                    matched[case]["unique_correct"].append(correct)

    def summarize(case_metrics):
        errors = [value for values in case_metrics.values() for value in values["errors"]]
        correct = [value for values in case_metrics.values() for value in values["correct"]]
        unique_correct = [value for values in case_metrics.values()
                          for value in values["unique_correct"]]
        return {
            "mae": float(np.mean(errors)) if errors else None,
            "selection_accuracy": float(np.mean(correct)) if correct else None,
            "unique_accuracy": float(np.mean(unique_correct)) if unique_correct else None,
            "unique_sets": len(unique_correct),
            "matched_sets": len(correct),
        }

    result = summarize(matched)
    result["per_case"] = {case: summarize({case: values})
                          for case, values in matched.items()}
    return result


def select_model(validation):
    return min(
        ("catboost", "random_forest"),
        key=lambda name: (-validation[name]["selection_accuracy"],
                          validation[name]["mae"]),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, default=Path("ml/models/training_report.json"))
    parser.add_argument("--catboost-iterations", type=int, nargs="+",
                        default=[100, 200, 300, 500],
                        help="Iteration counts compared using grouped validation")
    args = parser.parse_args()
    if any(iterations < 1 for iterations in args.catboost_iterations):
        parser.error("--catboost-iterations values must be positive")
    args.catboost_iterations = sorted(set(args.catboost_iterations))
    df = pd.read_json(args.dataset, lines=True)
    if len(df) == 0:
        raise SystemExit("No labeled examples")

    X = df[["location", "soil", "length", "width", "stories", "area",
            "story_height", "shape", "load_case"]]
    y = df["target_residual_drift_pct"].to_numpy()
    groups = df["base_id"].to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    g_train = groups[train_idx]
    g_test = groups[test_idx]

    cat_features = ["location", "soil", "shape", "load_case"]
    cat_idx = [X.columns.get_loc(c) for c in cat_features]

    folds = list(GroupKFold(n_splits=5).split(X_train, y_train, g_train))
    validation_predictions = {
        **{f"catboost_{iterations}": np.empty(len(X_train))
           for iterations in args.catboost_iterations},
        "random_forest": np.empty(len(X_train)),
        "baseline": np.empty(len(X_train)),
    }
    categorical = ["location", "soil", "shape", "load_case"]
    numeric = ["length", "width", "stories", "area", "story_height"]
    for tr, va in folds:
        for iterations in args.catboost_iterations:
            cat = CatBoostRegressor(iterations=iterations, learning_rate=0.08, depth=6,
                                    loss_function="MAE", random_seed=42, verbose=False,
                                    allow_writing_files=False, thread_count=-1)
            cat.fit(X_train.iloc[tr], y_train[tr], cat_features=cat_idx)
            validation_predictions[f"catboost_{iterations}"][va] = cat.predict(
                X_train.iloc[va]
            )

        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", Pipeline([("impute", SimpleImputer(strategy="median"))]), numeric),
        ])
        rf = Pipeline([("pre", pre), ("model", RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, max_features="sqrt",
            random_state=42, n_jobs=-1))])
        rf.fit(X_train.iloc[tr], y_train[tr])
        validation_predictions["random_forest"][va] = rf.predict(X_train.iloc[va])

        baseline = X_train.iloc[tr].copy()
        baseline["target"] = y_train[tr]
        means = baseline.groupby(["load_case", "story_height", "shape"])["target"].mean()
        fallback = float(np.mean(y_train[tr]))
        validation_predictions["baseline"][va] = [
            means.get((row.load_case, row.story_height, row.shape), fallback)
            for row in X_train.iloc[va].itertuples()
        ]

    iteration_validation = {
        str(iterations): evaluate_grouped(
            X_train, y_train, g_train,
            validation_predictions[f"catboost_{iterations}"],
        )
        for iterations in args.catboost_iterations
    }
    best_catboost_iterations = min(
        args.catboost_iterations,
        key=lambda iterations: (
            -iteration_validation[str(iterations)]["selection_accuracy"],
            iteration_validation[str(iterations)]["mae"],
        ),
    )
    validation = {
        "catboost": iteration_validation[str(best_catboost_iterations)],
        "random_forest": evaluate_grouped(
            X_train, y_train, g_train, validation_predictions["random_forest"]
        ),
        "baseline": evaluate_grouped(
            X_train, y_train, g_train, validation_predictions["baseline"]
        ),
    }
    selected_model = select_model(validation)

    cat = CatBoostRegressor(iterations=best_catboost_iterations, learning_rate=0.08, depth=6,
                            loss_function="MAE", random_seed=42, verbose=False,
                            allow_writing_files=False, thread_count=-1)
    cat.fit(X_train, y_train, cat_features=cat_idx)

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", Pipeline([("impute", SimpleImputer(strategy="median"))]), numeric),
    ])
    rf = Pipeline([("pre", pre), ("model", RandomForestRegressor(
        n_estimators=200, min_samples_leaf=2, max_features="sqrt",
        random_state=42, n_jobs=-1))])
    rf.fit(X_train, y_train)

    cat.save_model("ml/models/catboost.cbm")
    import joblib
    joblib.dump(rf, "ml/models/random_forest.joblib", compress=3)

    story_rows = []
    for row in df.iloc[train_idx].to_dict("records"):
        for story_index, (peak, residual) in enumerate(
            zip(row["peak_story"], row["residual_story"]), start=1
        ):
            story_rows.append({
                "location": row["location"],
                "soil": row["soil"],
                "length": row["length"],
                "width": row["width"],
                "stories": row["stories"],
                "area": row["area"],
                "story_height": row["story_height"],
                "shape": row["shape"],
                "load_case": row["load_case"],
                "story_index": story_index,
                "peak_horizontal_drift_pct": float(np.hypot(peak[0], peak[1])),
                "peak_vertical_deformation_pct": float(peak[2]),
                "residual_horizontal_drift_pct": float(np.hypot(residual[0], residual[1])),
                "residual_vertical_deformation_pct": float(residual[2]),
            })
    story_df = pd.DataFrame(story_rows)
    story_categorical = ["location", "soil", "shape", "load_case"]
    story_numeric = ["length", "width", "stories", "area", "story_height", "story_index"]
    story_preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), story_categorical),
        ("num", Pipeline([("impute", SimpleImputer(strategy="median"))]), story_numeric),
    ])
    story_model = Pipeline([
        ("pre", story_preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, max_features="sqrt",
            random_state=42, n_jobs=-1,
        )),
    ])
    story_targets = story_df[[
        "peak_horizontal_drift_pct",
        "peak_vertical_deformation_pct",
        "residual_horizontal_drift_pct",
        "residual_vertical_deformation_pct",
    ]]
    story_model.fit(story_df[story_categorical + story_numeric], story_targets)
    joblib.dump(story_model, "ml/models/story_random_forest.joblib", compress=3)

    test_story_rows = []
    for row in df.iloc[test_idx].to_dict("records"):
        for story_index, (peak, residual) in enumerate(
            zip(row["peak_story"], row["residual_story"]), start=1
        ):
            test_story_rows.append({
                "location": row["location"],
                "soil": row["soil"],
                "length": row["length"],
                "width": row["width"],
                "stories": row["stories"],
                "area": row["area"],
                "story_height": row["story_height"],
                "shape": row["shape"],
                "load_case": row["load_case"],
                "story_index": story_index,
                "peak_horizontal_drift_pct": float(np.hypot(peak[0], peak[1])),
                "peak_vertical_deformation_pct": float(peak[2]),
                "residual_horizontal_drift_pct": float(np.hypot(residual[0], residual[1])),
                "residual_vertical_deformation_pct": float(residual[2]),
            })
    test_story_df = pd.DataFrame(test_story_rows)
    test_story_features = test_story_df[story_categorical + story_numeric]
    story_test_targets = test_story_df[[
        "peak_horizontal_drift_pct",
        "peak_vertical_deformation_pct",
        "residual_horizontal_drift_pct",
        "residual_vertical_deformation_pct",
    ]]
    story_test_mae = mean_absolute_error(
        story_test_targets, story_model.predict(test_story_features), multioutput="raw_values"
    )

    baseline = X_train.copy()
    baseline["target"] = y_train
    means = baseline.groupby(["load_case", "story_height", "shape"])["target"].mean()
    fallback = float(np.mean(y_train))
    baseline_test_predictions = np.array([
        means.get((row.load_case, row.story_height, row.shape), fallback)
        for row in X_test.itertuples()
    ])
    selected_estimator = cat if selected_model == "catboost" else rf
    selected_test_predictions = selected_estimator.predict(X_test)
    test_baseline = evaluate_grouped(
        X_test, y_test, g_test, baseline_test_predictions
    )
    test_selected = evaluate_grouped(
        X_test, y_test, g_test, selected_test_predictions
    )

    report = {
        "seed": 42,
        "target": "residual_drift_pct",
        "units": "percentage points",
        "score_direction": "lower is better",
        "tie_tolerance_percentage_points": 0.0001,
        "mode": "independent_load_cases",
        "training_examples": len(train_idx),
        "story_training_examples": len(story_df),
        "story_test_examples": len(test_story_df),
        "story_test_mae_percentage_points": {
            "peak_horizontal_drift": float(story_test_mae[0]),
            "peak_vertical_deformation": float(story_test_mae[1]),
            "residual_horizontal_drift": float(story_test_mae[2]),
            "residual_vertical_deformation": float(story_test_mae[3]),
        },
        "test_examples": len(test_idx),
        "test_bases": len(set(g_test)),
        "selected_model": selected_model,
        "catboost_iterations_tested": args.catboost_iterations,
        "selected_catboost_iterations": best_catboost_iterations,
        "catboost_iteration_validation": iteration_validation,
        "validation_metrics": validation,
        "test_baseline": test_baseline,
        "test_selected": test_selected,
        "grouped_validation_folds": 5,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

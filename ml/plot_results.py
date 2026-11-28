import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "labeled_runs.jsonl"
REPORT = ROOT / "models" / "training_report.json"
OUT = ROOT / "results"


def savefig(name):
    path = OUT / name
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_json(DATA, lines=True)
    report = json.loads(REPORT.read_text())

    selected_label = ("CatBoost" if report["selected_model"] == "catboost"
                      else "Random Forest")
    methods = ["Baseline", selected_label]
    test_methods = [report["test_baseline"], report["test_selected"]]
    mae = [method["mae"] for method in test_methods]
    accuracy = [method["selection_accuracy"] for method in test_methods]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    bars = axes[0].bar(methods, mae, color=["#94a3b8", "#8faadc", "#5b8c85"])
    axes[0].set_title("Held-out test MAE")
    axes[0].set_ylabel("Residual drift (percentage points)")
    axes[0].set_yscale("log")
    axes[0].grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, mae):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value,
                     f"{value:.2e}", ha="center", va="bottom", fontsize=9)

    bars = axes[1].bar(methods, accuracy, color=["#94a3b8", "#8faadc", "#5b8c85"])
    axes[1].set_title("Held-out best-shape selection accuracy")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, accuracy):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value,
                     f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    savefig("model_metrics.png")

    iteration_metrics = report["catboost_iteration_validation"]
    iteration_rows = [
        {"Iterations": int(iterations), "Validation MAE": values["mae"],
         "Selection accuracy": values["selection_accuracy"],
         "Matched sets": values["matched_sets"],
         "Unique-winner sets": values["unique_sets"]}
        for iterations, values in sorted(iteration_metrics.items(), key=lambda item: int(item[0]))
    ]
    iteration_df = pd.DataFrame(iteration_rows)
    iteration_df.to_csv(OUT / "catboost_iterations.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(iteration_df["Iterations"], iteration_df["Selection accuracy"],
                 marker="o", color="#5470c6")
    axes[0].set_title("Grouped validation selection accuracy")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(alpha=0.25)
    axes[1].plot(iteration_df["Iterations"], iteration_df["Validation MAE"],
                 marker="o", color="#91cc75")
    axes[1].set_title("Grouped validation MAE")
    axes[1].set_ylabel("Residual drift (percentage points)")
    axes[1].grid(alpha=0.25)
    for ax in axes:
        ax.set_xlabel("CatBoost iterations")
    savefig("catboost_iterations.png")

    per_case = []
    for method, metrics in zip(methods, test_methods):
        for case, values in metrics["per_case"].items():
            per_case.append({"Method": method, "Load case": case.title(),
                             "MAE": values["mae"],
                             "Accuracy": values["selection_accuracy"]})
    per_case_df = pd.DataFrame(per_case)

    pivot = per_case_df.pivot(index="Method", columns="Load case", values="MAE")
    pivot = pivot.reindex(methods)
    ax = pivot.plot(kind="bar", figsize=(9, 5), width=0.75,
                    color={"Horizontal": "#5470c6", "Vertical": "#91cc75",
                           "Combined": "#fac858"})
    ax.set_title("Per-load-case held-out MAE")
    ax.set_ylabel("Residual drift (percentage points)")
    ax.set_xlabel("")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Load case")
    savefig("per_case_mae.png")

    heldout = df[
        (df["base_id"] == "1ba152308beba75f") & (df["story_height"] == 3.0)
    ].copy()
    heldout = heldout.sort_values(["load_case", "shape"])
    heldout.to_csv(OUT / "heldout_comparison.csv", index=False)

    pivot_scores = heldout.pivot(index="shape", columns="load_case",
                                 values="target_residual_drift_pct")
    pivot_scores = pivot_scores.reindex(["square", "rectangle", "circular", "L", "T", "U"])
    ax = pivot_scores.plot(kind="bar", figsize=(9, 5), width=0.75,
                           color={"horizontal": "#5470c6", "vertical": "#91cc75",
                                  "combined": "#fac858"})
    ax.set_title("Real held-out six-plan simulator scores")
    ax.set_ylabel("Residual horizontal drift (%)")
    ax.set_xlabel("Plan shape")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Load case")
    savefig("heldout_scores.png")

    summary = pd.DataFrame({
        "Method": methods,
        "Test MAE (percentage points)": mae,
        "Test selection accuracy": accuracy,
    })
    summary.to_csv(OUT / "model_metrics.csv", index=False)
    per_case_df.to_csv(OUT / "per_case_metrics.csv", index=False)
    validation_df = pd.DataFrame([
        {"Method": method, "MAE": values["mae"],
         "Selection accuracy": values["selection_accuracy"],
         "Matched sets": values["matched_sets"],
         "Unique-winner sets": values["unique_sets"]}
        for method, values in report["validation_metrics"].items()
    ])
    validation_df.to_csv(OUT / "validation_metrics.csv", index=False)
    unique_accuracy = report["test_selected"]["unique_accuracy"]
    unique_accuracy_label = ("not measurable (no unique-winner sets)"
                             if unique_accuracy is None else f"{unique_accuracy:.3f}")

    lines = [
        "# Generated results",
        "",
        "All values are predictions or simulator measurements for the independent-load-case workflow.",
        "",
        f"Selected model: **{selected_label}**, using grouped validation selection accuracy first and MAE as the tie-breaker.",
        "",
        "## CatBoost iteration sweep (grouped validation only)",
        "",
        iteration_df.to_markdown(index=False),
        "",
        "## Grouped validation model selection",
        "",
        validation_df.to_markdown(index=False),
        "",
        "## Model metrics",
        "",
        summary.to_markdown(index=False),
        "",
        "## Per-load-case metrics",
        "",
        per_case_df.to_markdown(index=False),
        "",
        "## Real held-out six-plan comparison",
        "",
        "Base design `1ba152308beba75f`: Talay, clay, 9.5 m × 9.5 m, 3 stories, 3 m per story.",
        "",
        heldout.pivot(index="shape", columns="load_case",
                      values="target_residual_drift_pct").reindex(
                          ["square", "rectangle", "circular", "L", "T", "U"]
                      ).to_markdown(),
        "",
        "All six structures tie within 0.0001 percentage points.",
        "",
        f"On the untouched test set, {report['test_selected']['unique_sets']} sets had a unique simulator winner; unique-winner accuracy is "
        f"{unique_accuracy_label}. Selection accuracy credits simulator ties, so a score of 1.0 here does not establish a useful ranking when every set is tied.",
    ]
    (OUT / "results.md").write_text("\n".join(lines))
    print(OUT / "results.md")


if __name__ == "__main__":
    main()

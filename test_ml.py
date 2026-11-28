import numpy as np
import pandas as pd

from ml.train_models import evaluate_grouped, select_model
from ml.label_dataset import default_output_path


def test_grouped_metrics_credit_all_simulator_ties():
    shapes = ["square", "rectangle", "circular", "L", "T", "U"]
    features = pd.DataFrame({
        "shape": shapes,
        "load_case": ["horizontal"] * 6,
        "story_height": [3.0] * 6,
    })
    metrics = evaluate_grouped(
        features,
        np.zeros(6),
        np.array(["base-1"] * 6),
        np.arange(6, dtype=float),
    )
    assert metrics["selection_accuracy"] == 1
    assert metrics["unique_sets"] == 0
    assert metrics["matched_sets"] == 1


def test_model_selection_uses_accuracy_then_mae():
    validation = {
        "catboost": {"selection_accuracy": 0.8, "mae": 0.001},
        "random_forest": {"selection_accuracy": 0.9, "mae": 0.01},
    }
    assert select_model(validation) == "random_forest"
    validation["catboost"]["selection_accuracy"] = 0.9
    assert select_model(validation) == "catboost"


def test_smoke_labels_use_a_separate_output_file():
    assert default_output_path(True).name == "smoke_runs.jsonl"
    assert default_output_path(False).name == "labeled_runs.jsonl"

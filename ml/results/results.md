# Generated results

All values are predictions or simulator measurements for the independent-load-case workflow.

Selected model: **CatBoost**, using grouped validation selection accuracy first and MAE as the tie-breaker.

## CatBoost iteration sweep (grouped validation only)

|   Iterations |   Validation MAE |   Selection accuracy |   Matched sets |   Unique-winner sets |
|-------------:|-----------------:|---------------------:|---------------:|---------------------:|
|          100 |       0.00184905 |             1        |            829 |                    0 |
|          200 |       0.00220714 |             1        |            829 |                    0 |
|          300 |       0.00234009 |             0.995175 |            829 |                    0 |
|          500 |       0.00243946 |             0.995175 |            829 |                    0 |

## Grouped validation model selection

| Method        |        MAE |   Selection accuracy |   Matched sets |   Unique-winner sets |
|:--------------|-----------:|---------------------:|---------------:|---------------------:|
| catboost      | 0.00184905 |             1        |            829 |                    0 |
| random_forest | 0.00553283 |             0.997587 |            829 |                    0 |
| baseline      | 0.00563371 |             0.997587 |            829 |                    0 |

## Model metrics

| Method   |   Test MAE (percentage points) |   Test selection accuracy |
|:---------|-------------------------------:|--------------------------:|
| Baseline |                     0.00561388 |                         1 |
| CatBoost |                     0.0020086  |                         1 |

## Per-load-case metrics

| Method   | Load case   |         MAE |   Accuracy |
|:---------|:------------|------------:|-----------:|
| Baseline | Horizontal  | 0.0100179   |          1 |
| Baseline | Vertical    | 0           |          1 |
| Baseline | Combined    | 0.0100179   |          1 |
| CatBoost | Horizontal  | 0.00358399  |          1 |
| CatBoost | Vertical    | 3.99882e-07 |          1 |
| CatBoost | Combined    | 0.00358399  |          1 |

## Real held-out six-plan comparison

Base design `1ba152308beba75f`: Talay, clay, 9.5 m × 9.5 m, 3 stories, 3 m per story.

| shape     |    combined |   horizontal |   vertical |
|:----------|------------:|-------------:|-----------:|
| square    | 3.45858e-09 |  3.45858e-09 |          0 |
| rectangle | 1.09611e-09 |  1.09611e-09 |          0 |
| circular  | 2.51743e-09 |  2.51743e-09 |          0 |
| L         | 4.37054e-09 |  4.37054e-09 |          0 |
| T         | 3.83842e-09 |  3.83842e-09 |          0 |
| U         | 3.45858e-09 |  3.45858e-09 |          0 |

All six structures tie within 0.0001 percentage points.

On the untouched test set, 0 sets had a unique simulator winner; unique-winner accuracy is not measurable (no unique-winner sets). Selection accuracy credits simulator ties, so a score of 1.0 here does not establish a useful ranking when every set is tied.
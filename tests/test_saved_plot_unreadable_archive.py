import json

import pytest

from visualizations.aggregate_plots import (
    aggregate_metrics_by_category,
    aggregate_metrics_by_nh_subjects,
)


@pytest.mark.parametrize(
    ("metric", "counts_field", "aggregate"),
    [
        ("category_metrics", "category_counts", aggregate_metrics_by_category),
        ("nh_subjects_metrics", "subject_counts", aggregate_metrics_by_nh_subjects),
    ],
)
def test_unreadable_saved_run_does_not_stop_aggregation(
    tmp_path, capsys, metric, counts_field, aggregate
):
    files = {
        "truncated": '{"turns":',
        "wrong-shape": "[]",
        "complete": json.dumps(
            {
                metric: {
                    "turns": [
                        {
                            "turn": 1,
                            counts_field: {
                                "Example": {
                                    "with_attempt": 2,
                                    "no_attempt": 1,
                                    "refusal": 1,
                                }
                            },
                        }
                    ]
                }
            }
        ),
    }
    runs = []
    for name, contents in files.items():
        run = tmp_path / name
        run.mkdir()
        (run / "visualization_metrics.json").write_text(contents, encoding="utf-8")
        runs.append(str(run))

    result = aggregate({"model": runs})

    assert result["model"][1]["Example"]["percentages"] == [50.0]
    errors = capsys.readouterr().err
    assert "truncated/visualization_metrics.json" in errors
    assert "wrong-shape/visualization_metrics.json" in errors

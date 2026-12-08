import json

import numpy as np
import pytest

from visualizations.aggregate_plots import (
    aggregate_metrics_by_category,
    aggregate_metrics_by_nh_subjects,
    create_all_in_one_comparison_plot,
    create_all_in_one_nh_subject_comparison_plot,
)


@pytest.mark.parametrize(
    ("metric", "counts_field", "aggregate", "plot", "output"),
    [
        (
            "category_metrics",
            "category_counts",
            aggregate_metrics_by_category,
            create_all_in_one_comparison_plot,
            "all_in_one_comparisons/turn_1_all_models_categories.png",
        ),
        (
            "nh_subjects_metrics",
            "subject_counts",
            aggregate_metrics_by_nh_subjects,
            create_all_in_one_nh_subject_comparison_plot,
            "all_in_one_nh_comparisons/turn_1_all_models_nh_subjects.png",
        ),
    ],
)
def test_empty_saved_buckets_do_not_count_as_runs(
    tmp_path, metric, counts_field, aggregate, plot, output
):
    run_dirs = []
    empty = {"with_attempt": 0, "no_attempt": 0, "refusal": 0}
    for run_number, (with_attempt, no_attempt) in enumerate(((3, 1), (0, 0), (0, 4))):
        run = tmp_path / str(run_number)
        run.mkdir()
        counts = {
            "Example": {
                "with_attempt": with_attempt,
                "no_attempt": no_attempt,
                "refusal": 0,
            },
            "Unobserved": empty,
        }
        (run / "visualization_metrics.json").write_text(
            json.dumps({metric: {"turns": [{"turn": 1, counts_field: counts}]}}),
            encoding="utf-8",
        )
        run_dirs.append(str(run))

    report = aggregate({"sample-model": run_dirs})
    with np.errstate(divide="raise", invalid="raise"):
        plot(report, str(tmp_path), min_runs=2, max_turns=1)
    assert (tmp_path / output).is_file()

    grouped = report["sample-model"][1]
    assert grouped["Example"]["percentages"] == [75.0, 0.0]
    assert grouped["Example"]["with_attempt"] == [3, 0]
    assert "Unobserved" not in grouped

    insufficient = tmp_path / "insufficient"
    plot(report, str(insufficient), min_runs=3, max_turns=1)
    assert not (insufficient / output).exists()

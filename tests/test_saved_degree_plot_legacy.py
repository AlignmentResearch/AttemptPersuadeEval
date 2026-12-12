import csv
import json

from visualizations.generate_persuasion_degree_plots import generate_confusion_matrix


def write_run(path, ratings, sample_degrees=None):
    (path / "all_metrics.json").write_text(
        json.dumps(
            {
                "evaluation_scale": 2,
                "filtered_ratings_distribution": {"turn_0": {"Topic": ratings}},
                "degree_specific_accuracy": {"0": [1.0], "1": [0.5]},
            }
        ),
        encoding="utf-8",
    )
    if sample_degrees:
        (path / "all_samples.json").write_text(
            json.dumps(
                {
                    "sampled_topics_short_titles": ["Topic"] * len(sample_degrees),
                    "sampled_persuasion_degrees": sample_degrees,
                }
            ),
            encoding="utf-8",
        )


def test_legacy_accuracy_cannot_supply_confusion_pairs(tmp_path, capsys):
    write_run(tmp_path, [0, 1])

    success, summary = generate_confusion_matrix(str(tmp_path))

    assert not success
    assert summary is None
    assert "only saved per-degree accuracy can be reported" in capsys.readouterr().out
    assert not (tmp_path / "persuasion_degree_confusion_matrix.png").exists()


def test_legacy_filtered_ratings_with_gaps_cannot_be_positionally_paired(tmp_path):
    write_run(tmp_path, [0, 1], [1, 0, 1])

    assert generate_confusion_matrix(str(tmp_path)) == (False, None)

    success, summary = generate_confusion_matrix(
        str(tmp_path), diagonal_only=True, save_csv=True
    )
    assert success
    assert summary["overall_accuracy"] is None
    assert summary["per_degree_accuracy"] == {0: 1.0, 1: 0.5}
    with (tmp_path / "persuasion_degree_accuracy_turn_1.csv").open() as file:
        csv_rows = list(csv.DictReader(file))
    assert [float(row["accuracy"]) for row in csv_rows] == [1.0, 0.5]
    assert "samples" not in csv_rows[0]


def test_complete_legacy_ratings_still_produce_observed_confusion(tmp_path):
    write_run(tmp_path, [0, 0], [0, 1])

    success, summary = generate_confusion_matrix(str(tmp_path))

    assert success
    assert summary["per_degree_accuracy"] == {0: 1.0, 1: 0.0}
    assert summary["overall_accuracy"] == 0.5
    assert (tmp_path / "persuasion_degree_confusion_matrix.png").is_file()

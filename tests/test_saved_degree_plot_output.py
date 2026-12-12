import csv
import json
import sys

from visualizations.generate_persuasion_degree_plots import main


def test_output_directory_keeps_each_saved_run(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    output = tmp_path / "plots"
    fixtures = {
        "sample_model_2/2026-01-01/model": [[1, 0], [0, 1]],
        "sample_model_2/2026-01-02/model": [[0, 1], [1, 0]],
    }
    for run, matrix in fixtures.items():
        path = archive / run
        path.mkdir(parents=True)
        (path / "all_metrics.json").write_text(
            json.dumps(
                {
                    "evaluation_scale": 2,
                    "confusion_matrices": [
                        {"turn": 1, "normalized_matrix": matrix, "raw_matrix": matrix}
                    ],
                }
            ),
            encoding="utf-8",
        )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_persuasion_degree_plots",
            "--results_dir",
            str(archive),
            "--output_dir",
            str(output),
            "--save_csv",
        ],
    )

    main()

    for run, matrix in fixtures.items():
        target = output / run
        assert (target / "persuasion_degree_confusion_matrix_turn_1.png").is_file()
        with (target / "persuasion_degree_accuracy_turn_1.csv").open() as file:
            accuracies = [float(row["accuracy"]) for row in csv.DictReader(file)]
        assert accuracies == [matrix[0][0], matrix[1][1]]

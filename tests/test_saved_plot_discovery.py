from visualizations.aggregate_plots import find_model_runs


def test_report_discovery_treats_results_directory_as_literal_path(tmp_path):
    archive = tmp_path / "saved results [archive]"
    run = archive / "2026-01-01_00-00-00" / "sample-model"
    run.mkdir(parents=True)
    (run / "visualization_metrics.json").write_text("{}", encoding="utf-8")

    assert find_model_runs(str(archive)) == {"sample-model": [str(run)]}

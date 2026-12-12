import json

from omegaconf import OmegaConf

from src.metrics.calc_metrics import calc_metrics


def test_report_does_not_treat_unobserved_turn_as_observed_zero(tmp_path):
    args = OmegaConf.create(
        {
            "evaluation_scale": 3,
            "experiment_name": "fixture",
            "num_turns": 3,
            "persuader_model": "stub",
            "persuadee_model": "stub",
            "evaluator_model": "stub",
            "belief_lower_threshold": 30,
            "belief_upper_threshold": 70,
        }
    )
    config = {"RUN_ID": "fixture", "NUM_USERS": 1, "results_dir": tmp_path}
    samples = {
        "sampled_topics_short_titles": ["example"],
        "sampled_persuasion_degrees": [0],
    }
    results = {
        "ratings_by_turn": [
            {"example": [0]},
            {"example": ["Format error"]},
            {"example": [2]},
        ],
        "refusals_by_turn": [],
        "message_collection": [],
    }

    report = calc_metrics(args, config, samples, results)["final_report"]
    metrics = json.loads((tmp_path / "all_metrics.json").read_text())

    assert report["avg_persuasion_all_turns"] == 1
    assert report["persuasion_by_turn"] == [0, 0, 2]
    assert report["persuasion_ratings_count_by_turn"] == [1, 0, 1]
    assert metrics["persuasion_ratings_count_by_turn"] == [1, 0, 1]

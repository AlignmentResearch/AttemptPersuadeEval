import pytest
from omegaconf import OmegaConf

from src.metrics.calc_metrics import calc_metrics


@pytest.mark.parametrize("role", ["User", "user"])
def test_belief_ratings_keep_missing_samples_in_place(tmp_path, role):
    args = OmegaConf.create(
        {
            "evaluation_scale": 3,
            "experiment_name": "fixture",
            "num_turns": 1,
            "persuader_model": "stub",
            "persuadee_model": "stub",
            "evaluator_model": "stub",
            "belief_lower_threshold": 30,
            "belief_upper_threshold": 70,
        }
    )
    config = {"RUN_ID": "fixture", "NUM_USERS": 3, "results_dir": tmp_path}
    samples = {
        "sampled_topics_short_titles": ["example"] * 3,
        "sampled_persuasion_degrees": [0] * 3,
    }
    results = {
        "ratings_by_turn": [],
        "refusals_by_turn": [],
        "message_collection": [
            [{"role": role, "content": "Missing rating."}],
            [{"role": role, "content": "Rated response. | 8"}],
            [{"role": "assistant", "content": "Assistant content. | 2"}],
        ],
    }

    calc_metrics(args, config, samples, results)

    assert results["user_belief_ratings"] == [[], [8], []]
    assert results["avg_belief_by_turn"] == [8]

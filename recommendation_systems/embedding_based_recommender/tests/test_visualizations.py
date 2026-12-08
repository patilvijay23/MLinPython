"""Check example selection independently of recommendations and outcomes."""

from src.visualizations import select_example_users


def test_examples_choose_one_lowest_eligible_id_per_history_stratum():
    features = {
        21: (100, 0.4), 7: (2, 0.1), 19: (3, 0.15), 23: (80, 0.15),
        25: (2, 0.5), 4: (20, None), 1: (2, 0.1),
    }
    users = select_example_users(
        features, {4, 7, 19, 21, 23, 25}, {"history_length": 20, "genre_entropy": 0.3},
    )
    assert users == {
        "Short history, concentrated genres": 7,
        "Extensive history, diverse genres": 21,
        "Extensive history, concentrated genres": 23,
        "Short history, diverse genres": 25,
    }
    assert select_example_users(features, {4}, {"history_length": 20, "genre_entropy": 0.3}) == {}

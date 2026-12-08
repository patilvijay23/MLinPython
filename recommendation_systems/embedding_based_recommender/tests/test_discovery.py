"""Test discovery eligibility, reproducibility, and tie handling on small inputs."""

import numpy as np
import pytest

from src.comparison import select_variant
from src.data import build_evaluation_windows, load_movielens
from src.discovery import discovery_ranker
from src.evaluation import EvaluationCatalog
from src.product_embeddings import ItemVectors
from test_data import SETTINGS, SPEC, csv_files, write_archive


@pytest.fixture
def discovery_data(tmp_path, csv_files):
    data = load_movielens(write_archive(tmp_path / "data.zip", csv_files), SPEC)
    snapshot = build_evaluation_windows(data, SETTINGS)["validation"].snapshot
    catalog = EvaluationCatalog.from_snapshot(snapshot)
    ids = snapshot.catalog["movieId"].to_numpy()
    return snapshot, catalog, ItemVectors(ids, np.tile([1.0, 0], (len(ids), 1)), {})


def test_discovery_masks_and_random_fallback(discovery_data):
    snapshot, catalog, vectors = discovery_data
    details = {}

    def recommend(strategy, user):
        return discovery_ranker(snapshot, catalog, vectors, strategy, 2, 1, 3, 42, details)(user)

    # The warm user has already explored Comedy via a multi-genre movie.
    assert recommend("relevance_unexplored", 101) == []
    assert details[101]["qualifying_genres"] == 0
    assert recommend("preferred", 101) == [40]
    assert details[101]["selected_catalog_size"] == 1

    # No profile means relevance-selected genres use the same seeded sample.
    random = recommend("random_unexplored", 400)
    assert random == recommend("random_unexplored", 400)
    assert random == recommend("relevance_unexplored", 400)
    assert not details[400]["has_profile"]
    assert 1 <= len(random) <= 3
    assert set(random) <= catalog.movies


def test_semantic_choice_favors_top_eligible_items(discovery_data):
    snapshot, catalog, vectors = discovery_data
    # A history with ratings but no known genres leaves both genres unexplored.
    catalog = EvaluationCatalog(
        catalog.movies, {300: {60, 40}}, {30: {"B"}, 40: {"B"}, 10: {"A"}, 20: {"A"}},
        catalog.positive_counts,
    )
    vectors = ItemVectors(vectors.movie_ids, np.array([[0, 1], [0, 1], [1, 0], [1, 0], [1, 0]]), {})
    details = {}
    rank = discovery_ranker(snapshot, catalog, vectors, "relevance_unexplored", 1, 1, 3, 42, details)
    # Genre B was already explored via a tag, even though the item's vector matches.
    assert rank(300) == [10, 20]
    assert details[300]["selected_genres"] == ["A"]


def test_metadata_selection_is_warm_validation_only_and_deterministic():
    def scores(warm, sparse):
        return [
            {"cohort": "warm", "k": 10, "ndcg": warm},
            {"cohort": "cold_or_sparse", "k": 10, "ndcg": sparse},
        ]

    trials = {"title_genres_tags": scores(0.3, 0.1), "title_genres": scores(0.3, 0.9)}
    assert select_variant(trials, "title_genres", "ndcg_at_10") == "title_genres"
    trials["title_genres_tags"] = scores(0.4, 0)
    assert select_variant(trials, "title_genres", "ndcg_at_10") == "title_genres_tags"


def test_history_features_split_multi_genre_support(discovery_data):
    from src.comparison import history_features, summarize_segments

    snapshot, _, _ = discovery_data
    histories = history_features(snapshot)
    assert histories[101][0] == 2
    assert histories[101][1] > 0
    assert histories[300] == (1, None)
    segments = summarize_segments([
        {"cohort": "warm", "userId": 101, "experiment": "E0", "variant": "none", "k": 10,
         "ndcg": 0.5, "recall": 0.25},
    ], histories, {"history_length": 2, "genre_entropy": 0.2})
    assert {row["segment"] for row in segments} == {"short", "diverse"}
    assert all(row["users"] == 1 and row["ndcg"] == 0.5 for row in segments)

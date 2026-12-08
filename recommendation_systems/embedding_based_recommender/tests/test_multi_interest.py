"""Check deterministic interests, candidate evidence, and exact retrieval."""

import numpy as np
import pandas as pd
import pytest

from src.product_embeddings import ItemVectors
from src.ranking import diversify, merge_candidates
from src.retrieval import DenseIndex, benchmark_exact
from src.user_embeddings import multi_interest_profiles


@pytest.fixture
def inputs():
    vectors = ItemVectors(np.arange(10, 16), np.repeat(np.eye(2), 3, axis=0), {})
    cutoff = pd.Timestamp("2020-01-01", tz="UTC")
    history = pd.DataFrame({"movieId": vectors.movie_ids, "rating": 5.0, "timestamp": cutoff})
    settings = {
        "weighting": "uniform", "recency_half_life_days": 365,
        "min_genre_interactions": 2, "max_clusters": 4, "min_cluster_size": 3,
    }
    return vectors, history, cutoff, settings


def test_genre_interests_split_multilabel_support_and_fall_back(inputs):
    vectors, history, cutoff, settings = inputs
    genres = {10: {"A", "B"}, 11: {"A"}, 12: {"B"}}
    interests = multi_interest_profiles(vectors, history, cutoff, genres, "genre", settings, 42)
    assert [(interest.label, interest.size) for interest in interests] == [("A", 2), ("B", 2)]
    assert [interest.strength for interest in interests] == pytest.approx([0.25, 0.25])
    for interest in interests:
        np.testing.assert_allclose(interest.vector, [1, 0])
    fallback = multi_interest_profiles(vectors, history.iloc[:1], cutoff, genres, "genre", settings, 42)
    assert fallback[0].label == "overall"


def test_cluster_memberships_are_seeded_and_require_two_supported_groups(inputs):
    vectors, history, cutoff, settings = inputs
    first = multi_interest_profiles(vectors, history, cutoff, {}, "cluster", settings, 42)
    repeat = multi_interest_profiles(vectors, history, cutoff, {}, "cluster", settings, 42)
    assert [(interest.label, interest.size) for interest in first] == [(item.label, 3) for item in repeat]
    assert len(first) == 2
    np.testing.assert_allclose([item.vector for item in first], [item.vector for item in repeat])
    assert {tuple(item.vector) for item in first} == {(1, 0), (0, 1)}
    fallback = multi_interest_profiles(vectors, history.iloc[:5], cutoff, {}, "cluster", settings, 42)
    assert [item.label for item in fallback] == ["overall"]


def test_filters_merge_evidence_and_diversity(inputs):
    vectors, history, cutoff, settings = inputs
    interests = multi_interest_profiles(vectors, history, cutoff, {}, "cluster", settings, 42)
    index = DenseIndex(vectors)
    assert index.search(np.array([1, 0]), 3, {10}, {10, 12, 13}) == [(12, 1), (13, 0)]
    candidates = merge_candidates([(interests[0], [(10, 0.9), (11, 0.8), (13, 0.7)]),
                                   (interests[1], [(10, 0.6)])], cutoff)
    assert [item.movie for item in candidates] == [10, 11, 13]
    assert candidates[0].evidence == {interests[0].label: 0.9, interests[1].label: 0.6}
    reranked = diversify(candidates, {10: {"A"}, 11: {"A"}, 13: {"B"}}, 2, 0.2)
    assert [item.movie for item in reranked] == [10, 13]


def test_faiss_matches_exact_with_filters_and_ties(inputs):
    pytest.importorskip("faiss")
    vectors, _, _, _ = inputs
    query = np.array([1.0, 0.0])
    exact = DenseIndex(vectors)
    flat = DenseIndex(vectors, "faiss_flat")
    assert exact.search(query, 3, {11}, {10, 11, 12, 15}) == flat.search(query, 3, {11}, {10, 11, 12, 15})
    result = benchmark_exact(vectors, [(query, {11})], 3)
    assert result["mean_top_k_overlap"] == 1
    assert result["max_common_score_error"] == 0

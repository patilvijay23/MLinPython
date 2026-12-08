"""Check cutoff-safe texts, stable vector rows, cache reuse, and user profiles."""

from types import SimpleNamespace
import sys

import numpy as np
from scipy.sparse import issparse

from src import product_embeddings
from src.data import build_evaluation_windows, load_movielens
from src.product_embeddings import ItemVectors, dense_items, movie_texts, sparse_items
from src.retrieval import cosine_order
from src.user_embeddings import profile_weights, user_profile
from test_data import SETTINGS, SPEC, csv_files, write_archive


def test_sparse_profiles_and_cutoff_metadata(tmp_path, csv_files):
    data = load_movielens(write_archive(tmp_path / "fixture.zip", csv_files), SPEC)
    snapshot = build_evaluation_windows(data, SETTINGS)["validation"].snapshot
    ids, texts = movie_texts(snapshot, ["title", "genres", "tags"])
    assert ids.tolist() == [10, 20, 30, 40, 60]
    assert texts[2] == "tags: a, tag"
    assert all("future tag" not in text and "last tag" not in text for text in texts)
    for method in ("tfidf", "count"):
        vectors = sparse_items(snapshot, ["title", "genres", "tags"], method)
        assert issparse(vectors.matrix)
        assert vectors.movie_ids.tolist() == ids.tolist()
        history = snapshot.positive_ratings.query("userId == 101")
        profile = user_profile(vectors, history, snapshot.cutoff)
        assert issparse(profile)
        assert sorted(cosine_order(vectors, profile)) == ids.tolist()
        assert user_profile(vectors, history.iloc[:0], snapshot.cutoff) is None


def test_weighting_and_dense_zero_vectors(tmp_path, csv_files):
    data = load_movielens(write_archive(tmp_path / "fixture.zip", csv_files), SPEC)
    snapshot = build_evaluation_windows(data, SETTINGS)["validation"].snapshot
    history = snapshot.positive_ratings.query("userId == 101")
    ids = np.array([10, 20])
    vectors = ItemVectors(ids, np.eye(2), {})
    half_life = 10 / 86400
    weights = profile_weights(history, snapshot.cutoff, "rating_and_recency", half_life)
    np.testing.assert_allclose(weights, [0.5, 0.8])
    np.testing.assert_allclose(user_profile(vectors, history, snapshot.cutoff), [2 ** -0.5] * 2)
    np.testing.assert_allclose(
        user_profile(vectors, history, snapshot.cutoff, "rating_and_recency", half_life),
        weights / np.linalg.norm(weights),
    )
    assert user_profile(ItemVectors(ids, np.zeros((2, 2)), {}), history, snapshot.cutoff) is None


def test_dense_cache_reload_and_metadata_invalidation(tmp_path, csv_files, monkeypatch):
    data = load_movielens(write_archive(tmp_path / "fixture.zip", csv_files), SPEC)
    snapshot = build_evaluation_windows(data, SETTINGS)["validation"].snapshot
    calls = []

    class Encoder:
        def __init__(self, name, **options):
            assert options["revision"] == "pinned"

        def encode(self, texts, **options):
            calls.append(texts)
            return np.tile([1, 0], (len(texts), 1))

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Encoder))
    monkeypatch.setattr(product_embeddings, "version", lambda name: "fixture")
    config = {
        "model_id": "fixture", "revision": "pinned", "expected_dimension": 2,
        "batch_size": 3, "device": "cpu", "l2_normalize": True,
    }
    args = (config, tmp_path / "items", tmp_path / "model")
    first = dense_items(snapshot, ["title"], *args)
    cached = dense_items(snapshot, ["title"], *args)
    changed = dense_items(snapshot, ["title", "tags"], *args)
    assert len(calls) == 2
    np.testing.assert_array_equal(first.movie_ids, cached.movie_ids)
    np.testing.assert_array_equal(first.matrix, cached.matrix)
    assert first.metadata["cache_key"] != changed.metadata["cache_key"]
    np.testing.assert_array_equal(first.matrix[2], [0, 0])


def test_exact_cosine_agrees_for_sparse_and_dense_and_breaks_ties_by_id():
    from scipy.sparse import csr_matrix

    ids = np.array([10, 20, 30, 40])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    profile = np.array([1.0, 0.0])
    expected = [20, 30, 10, 40]
    assert cosine_order(ItemVectors(ids, matrix, {}), profile) == expected
    assert cosine_order(ItemVectors(ids, csr_matrix(matrix), {}), csr_matrix(profile)) == expected

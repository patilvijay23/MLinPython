"""Build simple and rating/recency-weighted user profiles."""

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, issparse
from sklearn.preprocessing import normalize

from .data import MOVIE, TIME
from .product_embeddings import ItemVectors


def profile_weights(
    history: pd.DataFrame, cutoff: pd.Timestamp, mode: str, half_life_days: float
) -> np.ndarray:
    """Compute unit weights, rating divided by five, exponential decay, or both."""
    if mode not in {"uniform", "rating", "recency", "rating_and_recency"}:
        raise ValueError(f"Unknown user weighting mode: {mode}")
    weights = np.ones(len(history), dtype=np.float64)
    if mode in {"rating", "rating_and_recency"}:
        weights *= history["rating"].to_numpy() / 5
    if mode in {"recency", "rating_and_recency"}:
        if not np.isfinite(half_life_days) or half_life_days <= 0:
            raise ValueError("recency_half_life_days must be positive and finite")
        age = (cutoff - history[TIME]).dt.total_seconds().to_numpy() / 86400
        # Subtract the most recent age for numerical stability. This common factor
        # cancels when weights are divided by their sum.
        if len(age):
            weights *= np.exp2(-(age - age.min()) / half_life_days)
    return weights


def user_profile(
    vectors: ItemVectors, history: pd.DataFrame, cutoff: pd.Timestamp,
    mode: str = "uniform", half_life_days: float = 365,
) -> np.ndarray | csr_matrix | None:
    """Average positive history vectors and normalize. Return None without a usable direction."""
    if history.empty or vectors.matrix.shape[1] == 0:
        return None
    rows = np.searchsorted(vectors.movie_ids, history[MOVIE].to_numpy())
    if np.any(rows == len(vectors.movie_ids)) or not np.array_equal(vectors.movie_ids[rows], history[MOVIE]):
        raise ValueError("User history references a movie outside the item vectors")
    weights = profile_weights(history, cutoff, mode, half_life_days)
    weights /= weights.sum()
    items = vectors.matrix[rows]
    if issparse(items):
        profile = csr_matrix(weights.reshape(1, -1)) @ items
        profile.eliminate_zeros()
        return normalize(profile) if profile.nnz else None
    profile = weights @ items
    length = np.linalg.norm(profile)
    return profile / length if length else None


@dataclass(frozen=True)
class Interest:
    """A normalized direction with its historical support and most recent event."""

    label: str
    vector: np.ndarray
    size: int
    strength: float
    latest: pd.Timestamp


def multi_interest_profiles(
    vectors: ItemVectors, history: pd.DataFrame, cutoff: pd.Timestamp,
    genres: Mapping[int, set[str]], strategy: str, settings: Mapping[str, Any], seed: int,
) -> list[Interest]:
    """Build genre or K-means interests, with an overall profile fallback."""
    if strategy not in {"genre", "cluster"}:
        raise ValueError(f"Unknown interest strategy: {strategy}")
    if history.empty:
        return []
    if issparse(vectors.matrix):
        raise ValueError("Multi-interest profiles require dense item vectors")

    rows = np.searchsorted(vectors.movie_ids, history[MOVIE])
    if np.any(rows == len(vectors.movie_ids)) or not np.array_equal(vectors.movie_ids[rows], history[MOVIE]):
        raise ValueError("User history references a movie outside the item vectors")
    items = vectors.matrix[rows]
    usable = np.linalg.norm(items, axis=1) > 0
    items, history = items[usable], history.iloc[usable]
    if history.empty:
        return []

    weights = profile_weights(history, cutoff, settings["weighting"], settings["recency_half_life_days"])
    weights /= weights.sum()
    if strategy == "genre":
        memberships = [genres.get(movie, set()) for movie in history[MOVIE]]
        labels = sorted(set().union(*memberships))
        groups = []
        for label in labels:
            members = np.array([i for i, values in enumerate(memberships) if label in values], dtype=int)
            if len(members) >= settings["min_genre_interactions"]:
                fractions = np.array([len(memberships[i]) for i in members])
                groups.append((label, members, weights[members] / fractions))
    else:
        from sklearn.cluster import KMeans
        from threadpoolctl import threadpool_limits

        minimum = settings["min_cluster_size"]
        if minimum < 1 or settings["max_clusters"] < 1:
            raise ValueError("Cluster limits must be positive")
        count = min(settings["max_clusters"], len(items) // minimum, len(np.unique(items, axis=0)))
        groups = []
        if count >= 2:
            with threadpool_limits(limits=1):
                assignments = KMeans(n_clusters=count, n_init=10, random_state=seed).fit_predict(items)
            for label in range(count):
                members = np.flatnonzero(assignments == label)
                if len(members) >= minimum:
                    groups.append((f"cluster {label + 1}", members, weights[members]))

    def make_interest(label: str, members: np.ndarray, group_weights: np.ndarray) -> Interest | None:
        vector = group_weights @ items[members]
        norm = np.linalg.norm(vector)
        if norm == 0:
            return None
        return Interest(label, vector / norm, len(members), float(group_weights.sum()),
                        history.iloc[members][TIME].max())

    interests = [interest for label, members, mass in groups
                 if (interest := make_interest(label, members, mass)) is not None]
    if interests and (strategy == "genre" or len(interests) >= 2):
        return interests
    overall = make_interest("overall", np.arange(len(history)), weights)
    return [overall] if overall is not None else []

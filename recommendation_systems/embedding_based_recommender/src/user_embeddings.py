"""Build simple and rating/recency-weighted user profiles."""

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

"""Exact cosine retrieval over normalized sparse or dense item vectors."""

import numpy as np
from scipy.sparse import csr_matrix, issparse

from .product_embeddings import ItemVectors


def cosine_order(vectors: ItemVectors, profile: np.ndarray | csr_matrix) -> list[int]:
    """Order by cosine and movie ID, materializing only one score per item."""
    scores = vectors.matrix @ profile.T
    if issparse(scores):
        scores = scores.toarray()
    rows = np.lexsort((vectors.movie_ids, -np.asarray(scores).ravel()))
    return vectors.movie_ids[rows].tolist()

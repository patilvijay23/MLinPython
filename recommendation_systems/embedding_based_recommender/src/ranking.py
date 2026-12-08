"""Merge multi-interest candidates and optionally rerank for genre diversity."""

from dataclasses import dataclass
from math import sqrt
from typing import Mapping, Sequence

import pandas as pd

from .user_embeddings import Interest


@dataclass(frozen=True)
class Candidate:
    """One movie with its final relevance score and all contributing interests."""

    movie: int
    score: float
    evidence: dict[str, float]


def merge_candidates(
    batches: Sequence[tuple[Interest, list[tuple[int, float]]]],
    cutoff: pd.Timestamp, strength_weight: float = 0, recency_weight: float = 0,
    half_life_days: float = 365,
) -> list[Candidate]:
    """Rank by strongest interest contribution and retain all similarities."""
    evidence: dict[int, dict[str, float]] = {}
    scores: dict[int, float] = {}
    for interest, neighbors in batches:
        age = (cutoff - interest.latest).total_seconds() / 86400
        adjustment = strength_weight * interest.strength
        if recency_weight:
            adjustment += recency_weight * 2 ** (-age / half_life_days)
        for movie, cosine in neighbors:
            evidence.setdefault(movie, {})[interest.label] = cosine
            score = cosine + adjustment
            scores[movie] = max(scores.get(movie, score), score)
    return [Candidate(movie, scores[movie], evidence[movie])
            for movie in sorted(scores, key=lambda movie: (-scores[movie], movie))]


def diversify(
    candidates: Sequence[Candidate], genres: Mapping[int, set[str]], limit: int, penalty: float,
) -> list[Candidate]:
    """Greedily subtract maximum genre cosine similarity to items already selected."""
    if not 0 <= penalty <= 1:
        raise ValueError("Diversity penalty must be between zero and one")
    pool = list(candidates)
    selected: list[Candidate] = []

    def similarity(left: int, right: int) -> float:
        first, second = genres.get(left), genres.get(right)
        return len(first & second) / sqrt(len(first) * len(second)) if first and second else 0

    while pool and len(selected) < limit:
        best = max(range(len(pool)), key=lambda i: (
            pool[i].score - penalty * max(
                (similarity(pool[i].movie, item.movie) for item in selected), default=0
            ),
            -pool[i].movie,
        ))
        selected.append(pool.pop(best))
    return selected

"""Shared cutoff eligibility and offline ranking metrics."""

from dataclasses import dataclass
from itertools import combinations
from math import log2, sqrt
from typing import Iterable, Sequence

from .data import MOVIE, PAIR, Snapshot


@dataclass(frozen=True)
class EvaluationCatalog:
    """Cutoff-only item and user information shared by all recommenders."""

    movies: frozenset[int]
    seen: dict[int, set[int]]
    genres: dict[int, set[str]]
    positive_counts: dict[int, int]

    @classmethod
    def from_snapshot(cls, snapshot: Snapshot) -> "EvaluationCatalog":
        """Index cutoff catalog, exclusions, genres, and positive counts."""
        seen: dict[int, set[int]] = {}
        for user, movie in snapshot.seen[PAIR].itertuples(index=False, name=None):
            seen.setdefault(user, set()).add(movie)
        genres: dict[int, set[str]] = {}
        for movie, genre in snapshot.genres[[MOVIE, "genre"]].itertuples(index=False, name=None):
            genres.setdefault(movie, set()).add(genre)
        return cls(
            frozenset(snapshot.catalog[MOVIE]), seen, genres,
            snapshot.positive_ratings.groupby(MOVIE).size().to_dict(),
        )

    def eligible_list(self, user: int, candidates: Iterable[int], limit: int) -> list[int]:
        """Preserve rank order while removing unavailable, seen and duplicate items."""
        if limit < 1:
            raise ValueError("limit must be positive")
        excluded = self.seen.get(user, set()).copy()
        ranked = []
        for movie in candidates:
            if movie in self.movies and movie not in excluded:
                ranked.append(movie)
                excluded.add(movie)
                if len(ranked) == limit:
                    break
        return ranked

    def new_genre_items(self, user: int, movies: Iterable[int]) -> set[int]:
        """Identify items carrying any known genre absent from the user's seen history."""
        explored: set[str] = set()
        for movie in self.seen.get(user, ()):
            explored.update(self.genres.get(movie, ()))
        return {movie for movie in movies if self.genres.get(movie, set()) - explored}

    def novelty_scores(self, alpha: float) -> dict[int, float]:
        """Precompute smoothed self-information from historical positive counts."""
        if not alpha > 0:
            raise ValueError("popularity smoothing must be positive")
        total = sum(self.positive_counts.values()) + alpha * len(self.movies)
        return {movie: -log2((self.positive_counts.get(movie, 0) + alpha) / total)
                for movie in self.movies}


def ranking_metrics(
    ranked: Sequence[int], relevant: set[int], k: int,
    catalog: EvaluationCatalog, novelty: dict[int, float],
    new_targets: set[int], cold_targets: set[int],
) -> dict[str, float | int | None]:
    """Compute metrics for one eligible, unique ranking and one cutoff."""
    if k < 1:
        raise ValueError("k must be positive")
    items = ranked[:k]
    returned = set(items)
    hits = returned & relevant
    dcg = sum(1 / log2(rank + 1) for rank, movie in enumerate(items, 1) if movie in relevant)
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    distances = []
    for left, right in combinations(items, 2):
        left_genres, right_genres = catalog.genres.get(left), catalog.genres.get(right)
        if left_genres and right_genres:
            distances.append(1 - len(left_genres & right_genres) / sqrt(len(left_genres) * len(right_genres)))
    return {
        "recall": len(hits) / len(relevant) if relevant else None,
        "precision": len(hits) / k,
        "ndcg": dcg / ideal if ideal else None,
        "hit_rate": int(bool(hits)) if relevant else None,
        "diversity": sum(distances) / len(distances) if distances else None,
        "diversity_pairs": len(distances),
        "novelty": sum(novelty[movie] for movie in items) / len(items) if items else None,
        "new_genre_recall": len(returned & new_targets) / len(new_targets) if new_targets else None,
        "cold_item_recall": len(returned & cold_targets) / len(cold_targets) if cold_targets else None,
        "filled_slots": len(items),
    }


def catalog_coverage(ranked_lists: Iterable[Sequence[int]], catalog_size: int) -> float | None:
    """Divide the unique recommended item count by the common cutoff catalog size."""
    unique = {movie for ranking in ranked_lists for movie in ranking}
    return len(unique) / catalog_size if catalog_size else None

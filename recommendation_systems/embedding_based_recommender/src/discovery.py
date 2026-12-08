"""Genre exploration using only observed interactions and cutoff item vectors."""

from collections import Counter
from typing import Any, Callable

import numpy as np

from .data import MOVIE, USER, Snapshot
from .evaluation import EvaluationCatalog
from .product_embeddings import ItemVectors
from .user_embeddings import user_profile

STRATEGIES = ("preferred", "random_unexplored", "relevance_unexplored")


def discovery_ranker(
    snapshot: Snapshot, catalog: EvaluationCatalog, vectors: ItemVectors, strategy: str,
    genre_count: int, top_items: int, budget: int, seed: int,
    diagnostics: dict[int, dict[str, Any]],
) -> Callable[[int], list[int]]:
    """Rank within selected genres and record where the strategy cannot fill its budget."""
    if strategy not in STRATEGIES or min(genre_count, top_items, budget) < 1:
        raise ValueError("Invalid discovery strategy or nonpositive budget")
    if not isinstance(vectors.matrix, np.ndarray):
        raise ValueError("Genre discovery requires dense item vectors")
    genres = sorted({genre for labels in catalog.genres.values() for genre in labels})
    rows_by_genre = {
        genre: np.array([row for row, movie in enumerate(vectors.movie_ids)
                         if genre in catalog.genres.get(movie, ())], dtype=int)
        for genre in genres
    }
    histories = snapshot.positive_ratings.groupby(USER)
    positive_history = {int(user): history for user, history in histories}

    def rank(user: int) -> list[int]:
        history = positive_history.get(user)
        seen = catalog.seen.get(user, set())
        explored = {genre for movie in seen for genre in catalog.genres.get(movie, ())}
        eligible = np.fromiter((movie not in seen for movie in vectors.movie_ids), dtype=bool)
        direction = None if history is None else user_profile(vectors, history, snapshot.cutoff)
        has_profile = direction is not None
        # Population popularity supplies a common within-genre fallback for users without a profile.
        scores = (vectors.matrix @ direction if has_profile else np.array([
            catalog.positive_counts.get(movie, 0) for movie in vectors.movie_ids
        ]))
        preferred: Counter[str] = Counter()
        if history is not None:
            for movie in history[MOVIE]:
                labels = catalog.genres.get(movie, ())
                for genre in labels:
                    preferred[genre] += 1 / len(labels)

        pool = preferred.keys() if strategy == "preferred" else set(genres) - explored
        choices = {genre: rows_by_genre[genre][eligible[rows_by_genre[genre]]] for genre in sorted(pool)}
        choices = {genre: rows for genre, rows in choices.items() if len(rows)}
        if strategy == "preferred":
            selected = sorted(choices, key=lambda genre: (-preferred[genre], genre))[:genre_count]
        elif strategy == "random_unexplored" or not has_profile:
            rng = np.random.default_rng(np.random.SeedSequence([seed, user]))
            selected = rng.permutation(list(choices))[:genre_count].tolist()
        else:
            selected = sorted(choices, key=lambda genre: (
                -float(np.sort(scores[choices[genre]])[-top_items:].mean()), genre
            ))[:genre_count]

        selected_rows = np.unique(np.concatenate([choices[genre] for genre in selected])) if selected else np.array([], dtype=int)
        order = np.lexsort((vectors.movie_ids[selected_rows], -scores[selected_rows]))[:budget]
        diagnostics[user] = {
            "qualifying_genres": len(choices), "selected_genres": selected,
            "selected_catalog_size": len(selected_rows), "has_profile": has_profile,
        }
        return vectors.movie_ids[selected_rows[order]].tolist()

    return rank

"""Run chronological recommender comparisons and write local evaluation artifacts."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

from .data import EvaluationWindow, MOVIE, USER, build_audit, build_evaluation_windows, load_movielens
from .data_archive import DEFAULT_CONFIG, archive_spec, configured_path, load_config
from .evaluation import EvaluationCatalog, catalog_coverage, ranking_metrics


if TYPE_CHECKING:
    from .product_embeddings import ItemVectors


def popularity_order(catalog: EvaluationCatalog) -> list[int]:
    """Rank all available movies by historical positive count and ascending movie ID."""
    return sorted(catalog.movies, key=lambda movie: (-catalog.positive_counts.get(movie, 0), movie))


def evaluate_popularity(
    window: EvaluationWindow, ks: Sequence[int], alpha: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate a fixed E0 ranking for warm and cold or sparse users separately."""
    return evaluate_ranker(window, ks, alpha, popularity_ranker)


def popularity_ranker(catalog: EvaluationCatalog) -> Callable[[int], Iterable[int]]:
    """Build the E0 order once per cutoff."""
    order = popularity_order(catalog)
    return lambda user: order


def evaluate_ranker(
    window: EvaluationWindow, ks: Sequence[int], alpha: float,
    build_ranker: Callable[[EvaluationCatalog], Callable[[int], Iterable[int]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Score a cutoff-only ranker with the shared eligibility rules and cohorts."""
    if not ks or any(type(k) is not int or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("evaluation.k_values must contain distinct positive integers")
    catalog = EvaluationCatalog.from_snapshot(window.snapshot)
    start = perf_counter()
    rank = build_ranker(catalog)
    build_seconds = perf_counter() - start
    novelty = catalog.novelty_scores(alpha)
    max_k = max(ks)
    per_user = []
    for user, targets in window.targets.groupby(USER):
        relevant = set(targets[MOVIE])
        cold_targets = set(targets.loc[targets["cold_item"], MOVIE])
        new_targets = catalog.new_genre_items(user, relevant)
        cohort = "warm" if targets["warm_user"].iloc[0] else "cold_or_sparse"
        start = perf_counter()
        ranked = catalog.eligible_list(user, rank(user), max_k)
        latency = perf_counter() - start
        new_recommendations = catalog.new_genre_items(user, ranked)
        for k in ks:
            per_user.append({
                "userId": int(user), "cohort": cohort, "k": k, "target_count": len(relevant),
                "new_genre_target_count": len(new_targets), "cold_item_target_count": len(cold_targets),
                "recommendations": ranked[:k], "retrieval_seconds": latency,
                "new_genre_share": (sum(movie in new_recommendations for movie in ranked[:k]) /
                                    min(k, len(ranked))) if ranked else None,
                **ranking_metrics(ranked, relevant, k, catalog, novelty, new_targets, cold_targets),
            })

    metrics = ("recall", "precision", "ndcg", "hit_rate", "diversity", "novelty",
               "new_genre_recall", "new_genre_share", "cold_item_recall")
    summary = []
    for cohort in ("warm", "cold_or_sparse"):
        for k in ks:
            rows = [row for row in per_user if row["cohort"] == cohort and row["k"] == k]
            latencies = sorted(row["retrieval_seconds"] for row in rows)
            record = {
                "cohort": cohort, "k": k, "users": len(rows),
                "catalog_coverage": catalog_coverage(
                    (row["recommendations"] for row in rows), len(catalog.movies)
                ),
                "filled_slots": sum(row["filled_slots"] for row in rows),
                "diversity_pairs": sum(row["diversity_pairs"] for row in rows),
                "index_build_seconds": build_seconds,
                "retrieval_median_seconds": median(latencies) if latencies else None,
                "retrieval_p95_seconds": latencies[(95 * len(latencies) + 99) // 100 - 1] if latencies else None,
            }
            for metric in metrics:
                values = [row[metric] for row in rows if row[metric] is not None]
                record[metric] = mean(values) if values else None
                record[f"{metric}_users"] = len(values)
            summary.append(record)
    return summary, per_user


def run_popularity(config_path: Path) -> Path:
    """Write the E0 metrics and per-user results."""
    return run_experiment(config_path, "E0")


def evaluate_content(
    window: EvaluationWindow, experiment: str, fields: Sequence[str],
    config: dict[str, Any], config_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate TF-IDF or frozen MiniLM with precomputed user profiles."""
    from .product_embeddings import dense_items, sparse_items
    from .retrieval import cosine_order
    from .user_embeddings import user_profile

    start = perf_counter()
    if experiment == "E1":
        vectors = sparse_items(window.snapshot, fields)
    else:
        vectors = dense_items(
            window.snapshot, fields, config["embeddings"]["dense"],
            configured_path(config_path, config, "artifacts"),
            configured_path(config_path, config, "model_cache"),
        )
    metadata = {**vectors.metadata, "representation_seconds": perf_counter() - start}
    profile_settings = config["user_profiles"]
    mode = profile_settings["weighting"] if experiment in {"E3", "E4", "E5"} else "uniform"

    def build_ranker(catalog: EvaluationCatalog) -> Callable[[int], Iterable[int]]:
        if experiment in {"E4", "E5"}:
            return multi_interest_ranker(window, vectors, catalog, experiment, config, metadata)
        fallback = popularity_order(catalog)
        histories = window.snapshot.positive_ratings.groupby(USER)
        profiles = {
            user: user_profile(
                vectors, history, window.snapshot.cutoff, mode, profile_settings["recency_half_life_days"]
            )
            for user, history in histories
        }

        def rank(user: int) -> Iterable[int]:
            profile = profiles.get(user)
            return fallback if profile is None else cosine_order(vectors, profile)

        return rank

    settings = config["evaluation"]
    summary, users = evaluate_ranker(
        window, settings["k_values"], settings["popularity_smoothing"], build_ranker,
    )
    return metadata, summary, users


def multi_interest_ranker(
    window: EvaluationWindow, vectors: "ItemVectors", catalog: EvaluationCatalog,
    experiment: str, config: dict[str, Any], metadata: dict[str, Any],
) -> Callable[[int], Iterable[int]]:
    """Build an interest ranker whose candidate evidence stays outside the metric layer."""
    from importlib.metadata import version

    from .ranking import diversify, merge_candidates
    from .retrieval import DenseIndex
    from .user_embeddings import multi_interest_profiles

    cutoff = window.snapshot.cutoff
    strategy = "genre" if experiment == "E4" else "cluster"
    retrieval, ranking = config["retrieval"], config["ranking"]
    max_k = max(config["evaluation"]["k_values"])
    candidate_count = retrieval["candidate_count"]
    if candidate_count < max_k:
        raise ValueError("retrieval.candidate_count must be at least the largest evaluation K")
    backend = retrieval["dense_backend"]
    start = perf_counter()
    index = DenseIndex(vectors, backend)
    metadata.update({
        "profile_strategy": strategy, "dense_backend": backend,
        "dense_index_bytes_estimate": index.bytes, "dense_index_build_seconds": perf_counter() - start,
        "scikit-learn": version("scikit-learn"),
    })
    if backend == "faiss_flat":
        metadata["faiss-cpu"] = version("faiss-cpu")
    profile_settings = config["user_profiles"]
    profiles = {
        user: multi_interest_profiles(vectors, history, cutoff, catalog.genres, strategy,
                                      profile_settings, config["seed"])
        for user, history in window.snapshot.positive_ratings.groupby(USER)
    }
    metadata["historical_users_with_multiple_interests"] = sum(len(items) > 1 for items in profiles.values())
    genre_catalog: dict[str, set[int]] = {}
    if strategy == "genre" and retrieval.get("filter_genre_interests", False):
        for movie, genres in catalog.genres.items():
            for genre in genres:
                genre_catalog.setdefault(genre, set()).add(movie)
    fallback = popularity_order(catalog)

    def rank(user: int) -> Iterable[int]:
        interests = profiles.get(user, ())
        if not interests:
            return fallback
        excluded = catalog.seen.get(user, set())
        candidates = merge_candidates(
            [(interest, index.search(interest.vector, candidate_count, excluded,
                                     genre_catalog.get(interest.label))) for interest in interests],
            cutoff, ranking.get("interest_strength_weight", 0), ranking.get("interest_recency_weight", 0),
            profile_settings["recency_half_life_days"],
        )[:candidate_count]
        if not candidates:
            return fallback
        if ranking["diversity_reranking_enabled"]:
            candidates = diversify(candidates, catalog.genres, max_k, ranking.get("diversity_penalty", 0.15))
        return [candidate.movie for candidate in candidates]

    return rank


def run_experiment(config_path: Path, experiment: str, window_name: str | None = None) -> Path:
    """Write one experiment report and per-user rows for both windows."""
    config = load_config(config_path)
    spec = archive_spec(config)
    data = load_movielens(configured_path(config_path, config, "raw") / f"{spec.name}.zip", spec)
    settings = config["evaluation"]
    windows = build_evaluation_windows(data, settings)
    report = build_audit(data, spec, settings, windows)
    report["experiment"] = experiment
    report["timing"] = "Sequential pass at max configured K, including ranking and eligibility"
    report["metrics"] = {}
    details = []
    for name, window in windows.items():
        if window_name is not None and name != window_name:
            continue
        if experiment == "E0":
            summary, users = evaluate_popularity(window, settings["k_values"], settings["popularity_smoothing"])
            report["metrics"][name] = summary
            details.extend({"window": name, **row} for row in users)
            continue

        results_by_variant = {}
        for variant, fields in config["embeddings"]["metadata_variants"].items():
            metadata, summary, users = evaluate_content(window, experiment, fields, config, config_path)
            results_by_variant[variant] = {"representation": metadata, "summary": summary}
            details.extend({"window": name, "metadata_variant": variant, **row} for row in users)
        report["metrics"][name] = results_by_variant
    if experiment != "E0":
        report["user_profiles"] = (
            config["user_profiles"] if experiment in {"E3", "E4", "E5"} else {"weighting": "uniform"}
        )

    if experiment in {"E4", "E5"}:
        report["retrieval"] = config["retrieval"]
        report["ranking"] = config["ranking"]
        report["seed"] = config["seed"]

    suffix = f"_{window_name}" if window_name else ""
    results = configured_path(config_path, config, "results")
    results.mkdir(parents=True, exist_ok=True)
    output = results / f"{experiment.lower()}{suffix}_metrics.json"
    with TemporaryDirectory(dir=results) as directory:
        staged = Path(directory)
        (staged / output.name).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        user_output = staged / f"{experiment.lower()}{suffix}_users.csv"
        with user_output.open("w", encoding="utf-8", newline="") as handle:
            if details:
                writer = csv.DictWriter(handle, fieldnames=list(details[0]))
                writer.writeheader()
                writer.writerows(details)
        user_output.replace(results / user_output.name)
        (staged / output.name).replace(output)
    return output


def main() -> None:
    """Run a recommender experiment from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("E0", "E1", "E2", "E3", "E4", "E5"), default="E0")
    parser.add_argument("--window", choices=("validation", "test", "both"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    try:
        window = args.window or ("validation" if args.experiment in {"E4", "E5"} else "both")
        output = run_experiment(args.config, args.experiment, None if window == "both" else window)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{args.experiment} failed: {error}\n")
    print(f"Wrote {output} and {output.name.replace('_metrics.json', '_users.csv')}")


if __name__ == "__main__":
    main()

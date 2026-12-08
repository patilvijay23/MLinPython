"""Select metadata on validation, freeze the choices, and score the test window."""

import argparse
import csv
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from math import log
from pathlib import Path
from statistics import mean, median, pstdev
from tempfile import TemporaryDirectory
from typing import Any

from .data import MOVIE, USER, EvaluationWindow, Snapshot, build_audit, build_evaluation_windows, load_movielens
from .data_archive import DEFAULT_CONFIG, archive_spec, configured_path, load_config
from .experiments import evaluate_content, evaluate_popularity, evaluate_ranker

EXPERIMENTS = ("E0", "E1", "E2", "E3", "E4", "E5")


def select_variant(
    variants: dict[str, list[dict[str, Any]]], default: str, metric: str,
) -> str:
    """Maximize the configured warm validation metric and favor the default on ties."""
    metric_name, separator, raw_k = metric.rpartition("_at_")
    if not separator:
        raise ValueError("Expected a selection metric such as ndcg_at_10")
    k = int(raw_k)

    def key(variant: str) -> tuple[float, bool, str]:
        row = next((row for row in variants[variant] if row["cohort"] == "warm" and row["k"] == k), None)
        if row is None or metric_name not in row:
            raise ValueError(f"Selection metric {metric} is unavailable")
        score = row[metric_name]
        return (-(score if score is not None else float("-inf")), variant != default, variant)

    return min(variants, key=key)


def write_json(path: Path, payload: Any) -> None:
    """Publish the local report atomically."""
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        pending.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(path)


def seed_statistics(rows: tuple[dict[str, Any], ...], metric: str) -> dict[str, float] | None:
    """Aggregate one metric across seed runs with support."""
    values = [row[metric] for row in rows if row[metric] is not None]
    return {"mean": mean(values), "population_sd": pstdev(values)} if values else None


def evaluate_discovery(
    window: EvaluationWindow, config: dict[str, Any], config_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare matched genre budgets and keep each random seed's results."""
    from .discovery import STRATEGIES, discovery_ranker
    from .product_embeddings import dense_items

    embeddings = config["embeddings"]
    variant = embeddings["default_metadata_variant"]
    vectors = dense_items(
        window.snapshot, embeddings["metadata_variants"][variant], embeddings["dense"],
        configured_path(config_path, config, "artifacts"), configured_path(config_path, config, "model_cache"),
    )
    settings, discovery = config["evaluation"], config["discovery"]
    budget = config["retrieval"]["candidate_count"]
    if budget < max(settings["k_values"]):
        raise ValueError("The discovery candidate budget must cover the largest evaluation K")
    seeds = discovery["random_seeds"]
    if not seeds or len(seeds) != len(set(seeds)) or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Discovery random_seeds must be unique nonnegative integers")

    methods: dict[str, Any] = {}
    details = []
    for strategy in STRATEGIES:
        summaries = []
        for seed in (seeds if strategy == "random_unexplored" else [config["seed"]]):
            diagnostics: dict[int, dict[str, Any]] = {}
            summary, users = evaluate_ranker(
                window, settings["k_values"], settings["popularity_smoothing"],
                lambda catalog: discovery_ranker(
                    window.snapshot, catalog, vectors, strategy, discovery["genres_per_user"],
                    discovery["top_items_per_genre"], budget, seed, diagnostics,
                ),
            )
            for aggregate in summary:
                cohort, k = aggregate["cohort"], aggregate["k"]
                eligible = [diagnostics[row["userId"]] for row in users if row["cohort"] == cohort and row["k"] == k]
                aggregate["users_with_any_genre"] = sum(bool(item["selected_genres"]) for item in eligible)
                aggregate["users_below_genre_budget"] = sum(
                    len(item["selected_genres"]) < discovery["genres_per_user"] for item in eligible
                )
                aggregate["mean_selected_catalog_size"] = mean(
                    item["selected_catalog_size"] for item in eligible
                ) if eligible else None
            summaries.append({"seed": seed, "summary": summary})
            details.extend({"strategy": strategy, "seed": seed, **row, **diagnostics[row["userId"]]} for row in users)

        methods[strategy] = {
            "runs": summaries,
            "across_seeds": [
                {"cohort": rows[0]["cohort"], "k": rows[0]["k"], **{
                    metric: seed_statistics(rows, metric)
                    for metric in ("ndcg", "recall", "new_genre_recall", "new_genre_share", "catalog_coverage")
                }}
                for rows in zip(*(run["summary"] for run in summaries), strict=True)
            ],
        }
    return {"representation": vectors.metadata, "methods": methods}, details


def history_features(snapshot: Snapshot) -> dict[int, tuple[int, float | None]]:
    """Compute positive count and genre entropy using fractional movie memberships."""
    memberships = snapshot.genres.groupby(MOVIE)["genre"].agg(list).to_dict()
    genre_count = snapshot.genres["genre"].nunique()
    features = {}
    for user, history in snapshot.positive_ratings.groupby(USER):
        mass: Counter[str] = Counter()
        for movie in history[MOVIE]:
            genres = memberships.get(movie, [])
            for genre in genres:
                mass[genre] += 1 / len(genres)
        total = mass.total()
        entropy = (
            -sum((value / total) * log(value / total) for value in mass.values()) / log(genre_count)
            if total and genre_count > 1 else (0.0 if total else None)
        )
        features[int(user)] = len(history), entropy
    return features


def summarize_segments(
    rows: list[dict[str, Any]], histories: dict[int, tuple[int, float | None]],
    thresholds: dict[str, float | None],
) -> list[dict[str, Any]]:
    """Compare warm users by history length and genre entropy at each cutoff."""
    groups: dict[tuple[str, str, str, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        if row["cohort"] != "warm" or row["experiment"] == "discovery":
            continue
        count, entropy = histories[row["userId"]]
        for feature, value, lower, upper in (
            ("history_length", count, "short", "extensive"),
            ("genre_entropy", entropy, "concentrated", "diverse"),
        ):
            threshold = thresholds[feature]
            label = "unknown" if value is None or threshold is None else lower if value <= threshold else upper
            groups.setdefault((row["experiment"], row["variant"], feature, label, row["k"]), []).append(row)
    return [
        {"experiment": experiment, "variant": variant, "feature": feature, "segment": label,
         "k": k, "users": len(group), "ndcg": mean(row["ndcg"] for row in group),
         "recall": mean(row["recall"] for row in group)}
        for (experiment, variant, feature, label, k), group in sorted(groups.items())
    ]


def run_comparison(config_path: Path) -> Path:
    """Run validation ablations first and refit only frozen choices for chronological test."""
    config = load_config(config_path)
    spec = archive_spec(config)
    data = load_movielens(configured_path(config_path, config, "raw") / f"{spec.name}.zip", spec)
    settings = config["evaluation"]
    windows = build_evaluation_windows(data, settings)
    output = configured_path(config_path, config, "results")
    output.mkdir(parents=True, exist_ok=True)
    default = config["embeddings"]["default_metadata_variant"]
    variants = config["embeddings"]["metadata_variants"]
    report = build_audit(data, spec, settings, windows)
    resolved = deepcopy(config)
    resolved["evaluation"]["train_end_utc"] = windows["validation"].snapshot.cutoff.isoformat()
    resolved["evaluation"]["validation_end_utc"] = windows["test"].snapshot.cutoff.isoformat()
    selected: dict[str, Any] = {}
    rows = []

    training_features = history_features(windows["validation"].snapshot)
    warm_features = [value for value in training_features.values() if value[0] >= settings["min_positive_history"]]
    warm_entropies = [entropy for _, entropy in warm_features if entropy is not None]
    thresholds = {
        "history_length": median(value[0] for value in warm_features) if warm_features else None,
        "genre_entropy": median(warm_entropies) if warm_entropies else None,
    }
    report["experiments"] = {}
    report["warm_user_segments"] = {}
    for window_name in ("validation", "test"):
        window = windows[window_name]
        report["experiments"][window_name] = {}
        for experiment in EXPERIMENTS:
            trial_variants = ["none"] if experiment == "E0" else (
                list(variants) if window_name == "validation" else [selected[experiment]]
            )
            results = {}
            for variant in trial_variants:
                if experiment == "E0":
                    summary, details = evaluate_popularity(window, settings["k_values"], settings["popularity_smoothing"])
                    metadata = {}
                else:
                    metadata, summary, details = evaluate_content(window, experiment, variants[variant], config, config_path)
                results[variant] = {"representation": metadata, "summary": summary}
                rows.extend({"window": window_name, "experiment": experiment, "variant": variant, **row} for row in details)
            report["experiments"][window_name][experiment] = results
            if window_name == "validation":
                selected[experiment] = select_variant(
                    {variant: result["summary"] for variant, result in results.items()},
                    default, settings["selection_metric"],
                )

        report["warm_user_segments"][window_name] = summarize_segments(
            [row for row in rows if row["window"] == window_name],
            training_features if window_name == "validation" else history_features(window.snapshot),
            thresholds,
        )
        discovery, details = evaluate_discovery(window, config, config_path)
        report.setdefault("discovery", {})[window_name] = discovery
        rows.extend({"window": window_name, "experiment": "discovery", "variant": default, **row} for row in details)
        if window_name == "validation":
            frozen = {
                "dataset_sha256": data.archive_sha256, "config": resolved, "selected_metadata": selected,
                "training_segment_thresholds": thresholds,
                "selection": "Warm validation metric; ties prefer the configured default then variant name.",
                "discovery": "All three strategies use fixed budgets and seeds; no strategy is selected from test.",
            }
            lock = output / "comparison_frozen.json"
            write_json(lock, frozen)
            report["frozen_sha256"] = sha256(lock.read_bytes()).hexdigest()
            report["frozen"] = frozen

    fields = list(dict.fromkeys(key for row in rows for key in row))
    user_path = output / "comparison_users.csv"
    with TemporaryDirectory(dir=output) as directory:
        pending = Path(directory) / user_path.name
        with pending.open("w", encoding="utf-8", newline="") as handle:
            if fields:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        pending.replace(user_path)
    path = output / "comparison_metrics.json"
    write_json(path, report)
    return path


def main() -> None:
    """Run the frozen comparison using the configured MovieLens archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(f"Wrote {run_comparison(args.config)}")


if __name__ == "__main__":
    main()

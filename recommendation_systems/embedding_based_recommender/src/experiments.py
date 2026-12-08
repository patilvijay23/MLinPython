"""Run the chronological E0 baseline and write local evaluation artifacts."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Sequence

from .data import EvaluationWindow, MOVIE, USER, build_audit, build_evaluation_windows, load_movielens
from .data_archive import DEFAULT_CONFIG, archive_spec, configured_path, load_config
from .evaluation import EvaluationCatalog, catalog_coverage, ranking_metrics


def popularity_order(catalog: EvaluationCatalog) -> list[int]:
    """Rank all available movies by historical positive count and ascending movie ID."""
    return sorted(catalog.movies, key=lambda movie: (-catalog.positive_counts.get(movie, 0), movie))


def evaluate_popularity(
    window: EvaluationWindow, ks: Sequence[int], alpha: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate a fixed E0 ranking for warm and cold or sparse users separately."""
    if not ks or any(type(k) is not int or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("evaluation.k_values must contain distinct positive integers")
    catalog = EvaluationCatalog.from_snapshot(window.snapshot)
    start = perf_counter()
    order = popularity_order(catalog)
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
        ranked = catalog.eligible_list(user, order, max_k)
        latency = perf_counter() - start
        for k in ks:
            per_user.append({
                "userId": int(user), "cohort": cohort, "k": k, "target_count": len(relevant),
                "new_genre_target_count": len(new_targets), "cold_item_target_count": len(cold_targets),
                "recommendations": ranked[:k], "retrieval_seconds": latency,
                **ranking_metrics(ranked, relevant, k, catalog, novelty, new_targets, cold_targets),
            })

    metrics = ("recall", "precision", "ndcg", "hit_rate", "diversity", "novelty",
               "new_genre_recall", "cold_item_recall")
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
    """Write the E0 run report and per-user rows to the configured results directory."""
    config = load_config(config_path)
    spec = archive_spec(config)
    data = load_movielens(configured_path(config_path, config, "raw") / f"{spec.name}.zip", spec)
    settings = config["evaluation"]
    windows = build_evaluation_windows(data, settings)
    report = build_audit(data, spec, settings, windows)
    report["experiment"] = "E0"
    report["timing"] = "One sequential pass, prebuilt order, max configured K, eligibility included"
    report["metrics"] = {}
    details = []
    for name, window in windows.items():
        summary, users = evaluate_popularity(window, settings["k_values"], settings["popularity_smoothing"])
        report["metrics"][name] = summary
        details.extend({"window": name, **row} for row in users)

    results = configured_path(config_path, config, "results")
    results.mkdir(parents=True, exist_ok=True)
    output = results / "e0_metrics.json"
    with TemporaryDirectory(dir=results) as directory:
        staged = Path(directory)
        (staged / output.name).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        user_output = staged / "e0_users.csv"
        with user_output.open("w", encoding="utf-8", newline="") as handle:
            if details:
                writer = csv.DictWriter(handle, fieldnames=list(details[0]))
                writer.writeheader()
                writer.writerows(details)
        user_output.replace(results / user_output.name)
        (staged / output.name).replace(output)
    return output


def main() -> None:
    """Run the E0 experiment from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    try:
        output = run_popularity(args.config)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"E0 failed: {error}\n")
    print(f"Wrote {output} and e0_users.csv")


if __name__ == "__main__":
    main()

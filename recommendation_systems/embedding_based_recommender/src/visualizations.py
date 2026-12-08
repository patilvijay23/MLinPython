"""Export article figures and history-selected MovieLens examples."""

import argparse
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .comparison import EXPERIMENTS, history_features, write_json
from .data import EvaluationWindow, build_evaluation_windows, load_movielens
from .data_archive import DEFAULT_CONFIG, archive_spec, configured_path, load_config
from .evaluation import EvaluationCatalog
from .product_embeddings import ItemVectors, dense_items
from .user_embeddings import multi_interest_profiles, user_profile


COLORS = ["#39485B", "#007D84", "#3266A8", "#8754A1", "#B2572D", "#9A3760"]
DISCOVERY_LABELS = {
    "preferred": "Preferred genres",
    "random_unexplored": "Random unexplored",
    "relevance_unexplored": "Similarity-ranked unexplored",
}


def style() -> dict[str, Any]:
    """Keep type, color, and grid consistent across raster and vector exports."""
    return {
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 17,
        "axes.titleweight": "bold", "axes.labelcolor": "#344054",
        "text.color": "#172B40", "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.spines.bottom": False, "grid.color": "#DFE7EF",
        "axes.axisbelow": True, "xtick.color": "#344054", "ytick.color": "#344054",
        "svg.fonttype": "none", "svg.hashsalt": "movielens-recommender",
        "savefig.facecolor": "white",
    }


def save_figure(figure: plt.Figure, directory: Path, name: str, note: str) -> None:
    """Save a figure with a visible source note and reproducible SVG IDs."""
    figure.text(0.02, 0.02, note, fontsize=9, color="#475569")
    figure.subplots_adjust(bottom=0.19)
    figure.savefig(directory / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.2)
    figure.savefig(directory / f"{name}.svg", bbox_inches="tight", pad_inches=0.2, metadata={"Date": None})
    plt.close(figure)


def select_example_users(
    features: dict[int, tuple[int, float | None]], eligible: set[int],
    thresholds: dict[str, float | None],
) -> dict[str, int]:
    """Select the lowest user ID in each available crossed history stratum."""
    length, diversity = thresholds["history_length"], thresholds["genre_entropy"]
    if length is None or diversity is None:
        return {}
    selected: dict[str, int] = {}
    for user in sorted(eligible & features.keys()):
        count, entropy = features[user]
        if entropy is None:
            continue
        history = "Short history" if count <= length else "Extensive history"
        interests = "concentrated genres" if entropy <= diversity else "diverse genres"
        selected.setdefault(f"{history}, {interests}", user)
    return selected


def frozen_test_metrics(report: dict[str, Any], k: int) -> dict[str, list[dict[str, Any]]]:
    """Read test rows for the frozen variants in experiment order."""
    return {
        cohort: [
            next(row for row in report["experiments"]["test"][experiment][variant]["summary"]
                 if row["cohort"] == cohort and row["k"] == k)
            for experiment in EXPERIMENTS
            for variant in [report["frozen"]["selected_metadata"][experiment]]
        ]
        for cohort in ("warm", "cold_or_sparse")
    }


def metric_figures(report: dict[str, Any], directory: Path, k: int) -> list[str]:
    """Plot relevance, diversity, coverage, and discovery for frozen runs."""
    data = frozen_test_metrics(report, k)
    cohort_labels = {"warm": "Warm", "cold_or_sparse": "Cold or sparse"}
    note = f"MovieLens ml-latest-small · chronological test · K = {k}"
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    figure.subplots_adjust(top=0.78)
    figure.suptitle("Offline ranking quality by method", fontsize=17, fontweight="bold", x=0.08, ha="left")
    for axis, (cohort, rows) in zip(axes, data.items(), strict=True):
        axis.bar(EXPERIMENTS, [row["ndcg"] or 0 for row in rows], color=COLORS)
        axis.set_title(f"{cohort_labels[cohort]} · n = {rows[0]['users']}", fontsize=12)
        axis.grid(axis="y")
    axes[0].set_ylabel(f"NDCG@{k}")
    save_figure(figure, directory, "recommendation_quality", note)

    warm = data["warm"]
    figure, axis = plt.subplots(figsize=(8, 4.8))
    figure.subplots_adjust(right=0.77)
    for name, color, row in zip(EXPERIMENTS, COLORS, warm, strict=True):
        if row["diversity"] is not None and row["ndcg"] is not None:
            axis.scatter(row["diversity"], row["ndcg"], color=color, s=100, label=name,
                         edgecolor="white", linewidth=0.8)
    axis.set(title="Relevance and genre diversity", xlabel=f"Intra-list genre diversity@{k}",
             ylabel=f"NDCG@{k}")
    axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1), ncol=1)
    axis.grid()
    save_figure(figure, directory, "quality_vs_diversity",
                f"{note} · warm users, n = {warm[0]['users']} · diversity uses known genre pairs")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    figure.subplots_adjust(top=0.78)
    figure.suptitle("How much of the cutoff catalog appeared?", fontsize=17, fontweight="bold", x=0.08, ha="left")
    for axis, (cohort, rows) in zip(axes, data.items(), strict=True):
        axis.bar(EXPERIMENTS, [row["catalog_coverage"] or 0 for row in rows], color=COLORS)
        axis.set_title(f"{cohort_labels[cohort]} · n = {rows[0]['users']}", fontsize=12)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="y")
    axes[0].set_ylabel(f"Catalog coverage@{k}")
    save_figure(figure, directory, "catalog_coverage", note)

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True, sharey=True)
    figure.subplots_adjust(top=0.78, wspace=0.15)
    axes[0].invert_yaxis()
    figure.suptitle("Recall for previously unexplored genres", fontsize=17, fontweight="bold", x=0.08, ha="left")
    discovery = report["discovery"]["test"]["methods"]
    for axis, (cohort, rows) in zip(axes, data.items(), strict=True):
        rates, errors, support = [], [], []
        for method in DISCOVERY_LABELS:
            item = next(row for row in discovery[method]["across_seeds"] if row["cohort"] == cohort and row["k"] == k)
            base = next(row for row in discovery[method]["runs"][0]["summary"] if row["cohort"] == cohort and row["k"] == k)
            metric = item["new_genre_recall"]
            rates.append(metric["mean"] if metric is not None else 0)
            errors.append(metric["population_sd"] if metric is not None else 0)
            support.append(base["new_genre_recall_users"])
        axis.barh(list(DISCOVERY_LABELS.values()), rates, xerr=errors, capsize=3,
                  color=[COLORS[0], COLORS[2], COLORS[1]])
        axis.set_title(f"{cohort_labels[cohort]} · {support[0]} users with new-genre targets", fontsize=11)
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.set_xlabel(f"New-genre recall@{k}")
        axis.grid(axis="x")
        for index, (rate, support_count) in enumerate(zip(rates, support, strict=True)):
            if not support_count:
                axis.text(rate, index, " No eligible targets", va="center", fontsize=9)
    save_figure(figure, directory, "cross_genre_discovery",
                f"{note} · random bars show mean and population SD across fixed seeds")
    return ["recommendation_quality", "quality_vs_diversity", "catalog_coverage", "cross_genre_discovery"]


def latency_figure(benchmark: dict[str, Any], directory: Path) -> str:
    """Plot cutoff benchmark latency for matched exact CPU queries."""
    order = ["exact_cosine", "faiss_flat"]
    backend = benchmark["backends"]
    figure, axis = plt.subplots(figsize=(7.5, 4.2))
    positions = np.arange(len(order))
    for offset, measure, label, color in (
        (-0.17, "median_ms", "Median", COLORS[1]), (0.17, "p95_ms", "95th percentile", COLORS[2]),
    ):
        axis.bar(positions + offset, [backend[name][measure] for name in order], width=0.32, label=label, color=color)
    axis.set_xticks(positions, ["NumPy cosine", "FAISS flat"])
    axis.set(title="Exact retrieval latency", ylabel="Milliseconds per query")
    axis.grid(axis="y")
    figure.subplots_adjust(right=0.75)
    axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    name = "retrieval_latency"
    save_figure(figure, directory, name,
                f"MovieLens · {benchmark['queries']} queries · top {benchmark['candidate_count']} · "
                f"{benchmark['threads']} CPU thread · eligibility included")
    return name


def embedding_figures(
    window: EvaluationWindow, vectors: ItemVectors, user: int, stratum: str,
    config: dict[str, Any], directory: Path,
) -> tuple[list[str], dict[str, Any]]:
    """Fit one item-only PCA and project the same user's overall, genre, and cluster directions."""
    snapshot = window.snapshot
    catalog = EvaluationCatalog.from_snapshot(snapshot)
    history = snapshot.positive_ratings.loc[snapshot.positive_ratings["userId"].eq(user)]
    usable = np.linalg.norm(vectors.matrix, axis=1) > 0
    item_ids = vectors.movie_ids[usable]
    # A deterministic SVD keeps panel coordinates stable across runs.
    pca = PCA(n_components=2, svd_solver="covariance_eigh").fit(vectors.matrix[usable])
    points = pca.transform(vectors.matrix[usable])
    variance = pca.explained_variance_ratio_ * 100
    labels = [f"PC {index + 1} · {value:.1f}% variance" for index, value in enumerate(variance)]
    common_genres = snapshot.genres["genre"].value_counts().index[:5].tolist()
    colors = [next((genre for genre in common_genres if genre in catalog.genres.get(movie, ())), "Other")
              for movie in item_ids]
    colors = np.asarray(colors)

    figure, axis = plt.subplots(figsize=(9, 5))
    figure.subplots_adjust(right=0.74)
    for genre, color in zip(["Other", *common_genres], ["#B8C6D6", *COLORS[1:]]):
        mask = colors == genre
        axis.scatter(*points[mask].T, s=6, alpha=0.56, c=color, linewidths=0, label=genre)
    axis.set(title="Movie metadata in MiniLM embedding space", xlabel=labels[0], ylabel=labels[1])
    axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    save_figure(figure, directory, "product_embedding_pca",
                f"MovieLens · {len(item_ids):,} cutoff items · color uses the first matching named genre")

    settings = config["user_profiles"]
    overall = user_profile(vectors, history, snapshot.cutoff, settings["weighting"], settings["recency_half_life_days"])
    groups = {
        strategy: multi_interest_profiles(
            vectors, history, snapshot.cutoff, catalog.genres, strategy, settings, config["seed"],
        )
        for strategy in ("genre", "cluster")
    }
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.7), sharex=True, sharey=True)
    figure.subplots_adjust(top=0.78)
    figure.suptitle("One user, three views of historical interests", fontsize=17, fontweight="bold", x=0.08, ha="left")
    for axis in axes:
        axis.scatter(*points.T, s=4, alpha=0.24, c="#8EA4BB", linewidths=0)
        axis.set_xlabel(labels[0])
        axis.grid(alpha=0.35)
    axes[0].set_ylabel(labels[1])
    axes[0].set_title("Overall weighted mean", fontsize=12)
    if overall is not None:
        xy = pca.transform(np.asarray(overall).reshape(1, -1))[0]
        axes[0].scatter(*xy, s=105, marker="D", color=COLORS[1], edgecolor="white", zorder=3)
    for axis, (strategy, interests) in zip(axes[1:], groups.items(), strict=True):
        axis.set_title(f"{strategy.capitalize()} profiles", fontsize=12)
        strongest = sorted(interests, key=lambda interest: (-interest.strength, interest.label))[:4]
        for color, interest in zip(COLORS[1:], strongest):
            xy = pca.transform(interest.vector.reshape(1, -1))[0]
            axis.scatter(*xy, s=80, color=color, edgecolor="white", zorder=3,
                         label=f"{interest.label} · {interest.size}")
        if strongest:
            axis.legend(frameon=True, framealpha=0.92, fontsize=8, loc="upper right")
    save_figure(figure, directory, "user_interest_profiles",
                f"{stratum} · {len(history)} cutoff positives · same item PCA in every panel · up to four profiles")
    return ["product_embedding_pca", "user_interest_profiles"], {
        "stratum": stratum, "cutoff_positive_count": len(history), "items": len(item_ids),
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "genre_profiles": len(groups["genre"]), "cluster_profiles": len(groups["cluster"]),
    }


def recommendation_examples(
    users: dict[str, int], window: EvaluationWindow, per_user_path: Path, directory: Path,
    k: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Join the frozen rankings after history-only user selection."""
    import textwrap

    titles = window.snapshot.catalog.set_index("movieId")["title"].fillna("Title unavailable").to_dict()
    targets = window.targets.groupby("userId")["movieId"].agg(set).to_dict()
    rows = []
    with per_user_path.open(encoding="utf-8", newline="") as handle:
        rankings = {
            (int(row["userId"]), row["experiment"]): ast.literal_eval(row["recommendations"])
            for row in csv.DictReader(handle)
            if row["window"] == "test" and int(row["k"]) == k and row["experiment"] in EXPERIMENTS
            and int(row["userId"]) in users.values()
        }
    for stratum, user in users.items():
        for experiment in EXPERIMENTS:
            for rank, movie in enumerate(rankings[(user, experiment)], start=1):
                rows.append({"history_stratum": stratum, "experiment": experiment, "rank": rank,
                             "movieId": movie, "title": titles.get(movie) or "Title unavailable",
                             "held_out_positive": movie in targets[user]})
    if not rows:
        return rows, []

    methods = ("E0", "E4", "E5")
    example_n = min(3, k)
    figure, axes = plt.subplots(len(users), len(methods), squeeze=False, figsize=(12, 1.5 * len(users) + 1.6))
    figure.subplots_adjust(left=0.26, right=0.98, top=0.82, wspace=0.1, hspace=0.39)
    figure.suptitle("Recommendations for history-selected examples", fontsize=17, fontweight="bold", x=0.07, ha="left")
    for row_index, (stratum, user) in enumerate(users.items()):
        for column, experiment in enumerate(methods):
            axis = axes[row_index, column]
            axis.set_axis_off()
            if row_index == 0:
                axis.set_title(experiment, fontsize=12, loc="left")
            if column == 0:
                axis.text(-0.14, 0.57, stratum.replace(", ", "\n"), fontsize=11,
                          fontweight="bold", ha="right", va="center")
            for rank, movie in enumerate(rankings[(user, experiment)][:example_n], start=1):
                title = textwrap.shorten(titles.get(movie) or "Title unavailable", width=31, placeholder="…")
                hit = movie in targets[user]
                axis.text(0, 1.02 - rank * 0.22, f"{rank}. {title}" + (" *" if hit else ""),
                          fontsize=10, color=COLORS[1] if hit else "#344054")
    name = "example_recommendations"
    save_figure(figure, directory, name,
                f"MovieLens · top {example_n} per method · * marks an eligible held-out positive · local examples")
    return rows, [name]


def render_results(config_path: Path) -> Path:
    """Render figures from one verified frozen comparison and matching benchmark."""
    config = load_config(config_path)
    results = configured_path(config_path, config, "results")
    figures = configured_path(config_path, config, "figures")
    report_path = results / "comparison_metrics.json"
    report = json.loads(report_path.read_text())
    lock_path = results / "comparison_frozen.json"
    lock_bytes = lock_path.read_bytes()
    if sha256(lock_bytes).hexdigest() != report["frozen_sha256"] or json.loads(lock_bytes) != report["frozen"]:
        raise ValueError("Comparison report does not match the frozen settings")
    frozen = report["frozen"]["config"]
    spec = archive_spec(frozen)
    raw = configured_path(config_path, config, "raw")
    data = load_movielens(raw / f"{spec.name}.zip", spec)
    if data.archive_sha256 != report["frozen"]["dataset_sha256"]:
        raise ValueError("The local archive does not match the comparison")
    windows = build_evaluation_windows(data, frozen["evaluation"])
    window = windows["test"]
    benchmark_path = results / "exact_retrieval_benchmark.json"
    benchmark = json.loads(benchmark_path.read_text())
    if (benchmark["dataset_sha256"] != data.archive_sha256 or
            benchmark["cutoff"] != windows["validation"].snapshot.cutoff.isoformat()):
        raise ValueError("The retrieval benchmark uses a different dataset or validation cutoff")
    histories = history_features(window.snapshot)
    users = select_example_users(
        histories, set(window.targets.loc[window.targets["warm_user"], "userId"]),
        report["frozen"]["training_segment_thresholds"],
    )
    k_values = frozen["evaluation"]["k_values"]
    k = 10 if 10 in k_values else max(k_values)
    figures.mkdir(parents=True, exist_ok=True)
    projection = None
    examples: list[dict[str, Any]] = []
    with plt.rc_context(style()):
        stems = metric_figures(report, figures, k)
        stems.append(latency_figure(benchmark, figures))
        if users:
            embeddings = frozen["embeddings"]
            variant = report["frozen"]["selected_metadata"]["E5"]
            vectors = dense_items(
                window.snapshot, embeddings["metadata_variants"][variant], embeddings["dense"],
                configured_path(config_path, config, "artifacts"),
                configured_path(config_path, config, "model_cache"),
            )
            expected_key = report["experiments"]["test"]["E5"][variant]["representation"]["cache_key"]
            if vectors.metadata["cache_key"] != expected_key:
                raise ValueError("The projection needs the E5 item cache from the recorded run. Match its package versions.")
            stratum, user = min(users.items(), key=lambda item: (-histories[item[1]][0], item[1]))
            names, projection = embedding_figures(window, vectors, user, stratum, frozen, figures)
            stems.extend(names)
            projection.update({"metadata_variant": variant, "cache_key": vectors.metadata["cache_key"]})
            examples, names = recommendation_examples(
                users, window, results / "comparison_users.csv", figures, k,
            )
            stems.extend(names)
    examples_path = figures / "recommendation_examples.csv"
    if examples:
        with examples_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(examples[0]))
            writer.writeheader()
            writer.writerows(examples)

    manifest = figures / "figure_manifest.json"
    write_json(manifest, {
        "comparison_sha256": sha256(report_path.read_bytes()).hexdigest(),
        "frozen_sha256": report["frozen_sha256"],
        "benchmark_sha256": sha256(benchmark_path.read_bytes()).hexdigest(),
        "example_results_sha256": sha256((results / "comparison_users.csv").read_bytes()).hexdigest(),
        "k": k, "projection": projection, "matplotlib": matplotlib.__version__,
        "example_selection": "Lowest original user ID with eligible targets in each crossed warm history stratum",
        "example_strata": list(users), "example_table": examples_path.name if examples else None,
        "figures": {stem: [f"{stem}.png", f"{stem}.svg"] for stem in stems},
    })
    return manifest


def main() -> None:
    """Render the article figure package."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(f"Wrote {render_results(args.config)}")


if __name__ == "__main__":
    main()

"""Check shared evaluation and E0 against hand-calculated examples."""

from math import log2, sqrt

import pytest

from src.data import build_evaluation_windows, load_movielens
from src.evaluation import EvaluationCatalog, catalog_coverage, ranking_metrics
from src.experiments import evaluate_popularity, popularity_order
from test_data import SETTINGS, SPEC, csv_files, write_archive


def test_metrics_and_eligibility_by_hand():
    catalog = EvaluationCatalog(
        frozenset({1, 2, 3, 4, 5}), {10: {1}},
        {1: {"Action"}, 2: {"Action"}, 3: {"Action", "Comedy"}, 4: {"Drama"}},
        {1: 2, 2: 1},
    )
    ranked = catalog.eligible_list(10, [1, 99, 2, 2, 3, 5], 4)
    assert ranked == [2, 3, 5]
    relevant = {3, 4}
    new_targets = catalog.new_genre_items(10, relevant)
    assert new_targets == {3, 4}
    scores = ranking_metrics(ranked, relevant, 4, catalog, catalog.novelty_scores(1), new_targets, {4})
    assert scores == pytest.approx({
        "recall": 0.5, "precision": 0.25, "ndcg": (1 / log2(3)) / (1 + 1 / log2(3)),
        "hit_rate": 1, "diversity": 1 - 1 / sqrt(2), "diversity_pairs": 1,
        "novelty": (2 + 3 + 3) / 3, "new_genre_recall": 0.5,
        "cold_item_recall": 0, "filled_slots": 3,
    })
    assert catalog_coverage([ranked, [3, 4]], 5) == 0.8


def test_undefined_metrics_and_empty_cohorts(tmp_path, csv_files):
    catalog = EvaluationCatalog(frozenset({1}), {}, {}, {})
    scores = ranking_metrics([], set(), 5, catalog, catalog.novelty_scores(1), set(), set())
    for name in ("recall", "ndcg", "hit_rate", "diversity", "novelty", "new_genre_recall", "cold_item_recall"):
        assert scores[name] is None
    assert scores["precision"] == 0
    assert catalog_coverage([], 0) is None

    csv_files["tags.csv"] = "userId,movieId,tag,timestamp\n"
    data = load_movielens(write_archive(tmp_path / "empty.zip", csv_files), SPEC)
    summary, rows = evaluate_popularity(build_evaluation_windows(data, SETTINGS)["validation"], [5], 1)
    assert rows == []
    assert all(row["users"] == 0 and row["ndcg"] is None and row["ndcg_users"] == 0 for row in summary)


def test_e0_uses_only_cutoff_events(tmp_path, csv_files):
    data = load_movielens(write_archive(tmp_path / "original.zip", csv_files), SPEC)
    before = build_evaluation_windows(data, SETTINGS)["validation"]
    catalog = EvaluationCatalog.from_snapshot(before.snapshot)
    assert catalog.positive_counts == {10: 1, 20: 1, 60: 1}
    assert popularity_order(catalog) == [10, 20, 60, 30, 40]
    # A low rating and a tag both exclude their movie, even without positive history.
    assert catalog.eligible_list(200, popularity_order(catalog), 5) == [60, 30, 40]
    assert catalog.eligible_list(300, popularity_order(catalog), 5) == [10, 20, 30]
    summary, rows = evaluate_popularity(before, [2, 5], 1)
    assert rows[0]["recommendations"] == [60, 30]
    assert rows[0]["recall"] == 1
    assert rows[0]["cold_item_recall"] == 1
    assert summary[0]["users"] == 1 and summary[0]["catalog_coverage"] == 0.4

    csv_files["ratings.csv"] = csv_files["ratings.csv"].replace("200,50,4.0,30", "200,50,1.0,30")
    csv_files["tags.csv"] += "101,50,new tag,21\n"
    changed = load_movielens(write_archive(tmp_path / "changed.zip", csv_files), SPEC)
    after = build_evaluation_windows(changed, SETTINGS)["validation"]
    _, changed_rows = evaluate_popularity(after, [2, 5], 1)
    assert [{k: v for k, v in row.items() if k != "retrieval_seconds"} for row in rows] == [
        {k: v for k, v in row.items() if k != "retrieval_seconds"} for row in changed_rows
    ]

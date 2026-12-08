"""Load MovieLens and construct cutoff-aware snapshots and evaluation cohorts."""

import csv
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from io import TextIOWrapper
from math import ceil
from pathlib import Path
from platform import python_version
from typing import Any, Mapping
from zipfile import ZipFile

import pandas as pd

from .data_archive import ArchiveSpec, open_verified_archive


MOVIE = "movieId"
USER = "userId"
TIME = "timestamp"
PAIR = [USER, MOVIE]
COLUMNS = {
    "movies.csv": [MOVIE, "title", "genres"],
    "ratings.csv": [USER, MOVIE, "rating", TIME],
    "tags.csv": [USER, MOVIE, "tag", TIME],
    "links.csv": [MOVIE, "imdbId", "tmdbId"],
}


@dataclass(frozen=True)
class MovieLensData:
    """Validated tables with preserved IDs, UTC events, and normalized genres."""

    movies: pd.DataFrame
    genres: pd.DataFrame
    ratings: pd.DataFrame
    tags: pd.DataFrame
    links: pd.DataFrame
    archive_sha256: str
    blank_tag_rows: int


@dataclass(frozen=True)
class Snapshot:
    """Catalog and user events observable through an inclusive UTC cutoff."""

    cutoff: pd.Timestamp
    catalog: pd.DataFrame
    genres: pd.DataFrame
    ratings: pd.DataFrame
    tags: pd.DataFrame
    positive_ratings: pd.DataFrame
    seen: pd.DataFrame


@dataclass(frozen=True)
class EvaluationWindow:
    """A historical snapshot and eligible targets in its following label window."""

    snapshot: Snapshot
    end: pd.Timestamp
    rating_count: int
    tag_count: int
    positive_count: int
    unavailable_count: int
    seen_count: int
    targets: pd.DataFrame


def _read_table(archive: ZipFile, member: str, columns: list[str]) -> pd.DataFrame:
    """Read a CSV with explicit header and record length checks."""
    with archive.open(member) as source, TextIOWrapper(source, encoding="utf-8", newline="") as text:
        reader = csv.reader(text, strict=True)
        try:
            header = next(reader, [])
            missing = set(columns).difference(header)
            if missing:
                raise ValueError(f"{member} missing required columns: {', '.join(sorted(missing))}")
            if len(set(header)) != len(header):
                raise ValueError(f"{member} has duplicate column names")

            rows = []
            for row in reader:
                if len(row) != len(header):
                    raise ValueError(f"{member} has the wrong number of fields at line {reader.line_num}")
                rows.append(row)
        except csv.Error as error:
            raise ValueError(f"{member} has malformed CSV at line {reader.line_num}: {error}") from error
    return pd.DataFrame(rows, columns=header, dtype="string")[columns]


def _integer_field(table: pd.DataFrame, column: str, file: str, *, minimum: int) -> pd.Series:
    """Parse an integer column and reject missing, malformed, or out-of-range values."""
    values = table[column].str.strip()
    if not values.str.fullmatch(r"[0-9]+").all():
        raise ValueError(f"{file}.{column} must contain integers >= {minimum}")
    try:
        parsed = values.astype("int64")
    except (ValueError, OverflowError) as error:
        raise ValueError(f"{file}.{column} contains an out-of-range integer") from error
    if parsed.lt(minimum).any():
        raise ValueError(f"{file}.{column} must contain integers >= {minimum}")
    return parsed


def load_movielens(path: Path, spec: ArchiveSpec) -> MovieLensData:
    """Verify the ZIP and validate the four source tables before deriving data."""
    with open_verified_archive(path, spec) as (archive, digest):
        tables = {
            file: _read_table(archive, f"{spec.name}/{file}", columns)
            for file, columns in COLUMNS.items()
        }
    movies, ratings, tags, links = (tables[file] for file in COLUMNS)
    if movies.empty or ratings.empty:
        raise ValueError("movies.csv and ratings.csv must contain data")

    for file, table in tables.items():
        table[MOVIE] = _integer_field(table, MOVIE, file, minimum=1)
        if USER in table:
            table[USER] = _integer_field(table, USER, file, minimum=1)
        if TIME in table:
            seconds = _integer_field(table, TIME, file, minimum=0)
            table[TIME] = pd.to_datetime(seconds, unit="s", utc=True, errors="coerce")
            if table[TIME].isna().any():
                raise ValueError(f"{file}.{TIME} contains seconds outside the supported UTC range")

    for file, key in (("movies.csv", [MOVIE]), ("links.csv", [MOVIE]), ("ratings.csv", PAIR)):
        if tables[file].duplicated(key).any():
            raise ValueError(f"{file} has duplicate {'/'.join(key)} keys")

    for file in ("ratings.csv", "tags.csv", "links.csv"):
        if not tables[file][MOVIE].isin(movies[MOVIE]).all():
            raise ValueError(f"{file} references an unknown movieId")

    scores = pd.to_numeric(ratings["rating"], errors="coerce")
    valid_scores = scores.between(0.5, 5.0) & ((scores * 2) % 1).eq(0)
    if not valid_scores.fillna(False).all():
        raise ValueError("ratings.csv.rating must be between 0.5 and 5.0 in half-star increments")
    ratings["rating"] = scores.astype("float64")

    for column in ("imdbId", "tmdbId"):
        values = links[column].str.strip()
        if not (values.eq("") | values.str.fullmatch(r"[0-9]+")).all():
            raise ValueError(f"links.csv.{column} must contain digit strings or empty values")
        links[column] = values.replace("", pd.NA)

    movies["title"] = movies["title"].str.strip().replace("", pd.NA)
    genres = movies[[MOVIE, "genres"]].assign(genre=movies["genres"].str.split("|"))
    genres = genres[[MOVIE, "genre"]].explode("genre")
    genres["genre"] = genres["genre"].astype("string").str.strip()
    genres = genres.loc[~genres["genre"].isin(["", "(no genres listed)"])].drop_duplicates()

    tags["tag"] = tags["tag"].str.strip()
    blank_tags = tags["tag"].eq("")
    return MovieLensData(
        movies=movies[[MOVIE, "title"]].sort_values(MOVIE, ignore_index=True),
        genres=genres.sort_values([MOVIE, "genre"], ignore_index=True),
        ratings=ratings.sort_values([TIME, USER, MOVIE], ignore_index=True),
        tags=tags.loc[~blank_tags].sort_values([TIME, USER, MOVIE, "tag"], ignore_index=True),
        links=links.sort_values(MOVIE, ignore_index=True),
        archive_sha256=digest,
        blank_tag_rows=int(blank_tags.sum()),
    )


def _resolve_cutoff(
    ordered: pd.Series, explicit: str | datetime | None, quantile: float, name: str
) -> pd.Timestamp:
    """Use an explicitly zoned timestamp or a nearest-rank observed timestamp."""
    if explicit is None:
        if not 0 < quantile < 1:
            raise ValueError(f"{name}_quantile must fall strictly between 0 and 1")
        return ordered.iloc[ceil(quantile * len(ordered)) - 1]

    cutoff = pd.Timestamp(explicit)
    if pd.isna(cutoff) or cutoff.tzinfo is None:
        raise ValueError(f"{name}_utc must include a UTC offset")
    return cutoff.tz_convert("UTC")


def resolve_cutoffs(
    ratings: pd.DataFrame, settings: Mapping[str, Any]
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Resolve global cutoffs and ensure all three rating windows contain data."""
    ordered = ratings[TIME].sort_values()
    train_end = _resolve_cutoff(
        ordered, settings["train_end_utc"], settings["train_end_quantile"], "train_end"
    )
    validation_end = _resolve_cutoff(
        ordered, settings["validation_end_utc"], settings["validation_end_quantile"], "validation_end"
    )
    if not ordered.iloc[0] <= train_end < validation_end < ordered.iloc[-1]:
        raise ValueError("cutoffs must leave nonempty training, validation, and test rating windows")
    if not ((ordered > train_end) & (ordered <= validation_end)).any():
        raise ValueError("the cutoffs leave the validation rating window empty")
    return train_end, validation_end


def build_snapshot(data: MovieLensData, cutoff: pd.Timestamp, positive_rating: float) -> Snapshot:
    """Freeze available movies, genres, tags, ratings and seen pairs at the cutoff."""
    ratings = data.ratings.loc[data.ratings[TIME].le(cutoff)].copy()
    tags = data.tags.loc[data.tags[TIME].le(cutoff)].copy()
    events = pd.concat([ratings[PAIR + [TIME]], tags[PAIR + [TIME]]], ignore_index=True)
    observed = events.groupby(MOVIE, sort=True)[TIME].min().rename("first_observed")
    catalog = data.movies.merge(observed, on=MOVIE, how="inner")
    catalog["cold_item"] = ~catalog[MOVIE].isin(ratings[MOVIE])

    return Snapshot(
        cutoff=cutoff,
        catalog=catalog,
        genres=data.genres.loc[data.genres[MOVIE].isin(catalog[MOVIE])].copy(),
        ratings=ratings,
        tags=tags,
        positive_ratings=ratings.loc[ratings["rating"].ge(positive_rating)].copy(),
        seen=events[PAIR].drop_duplicates().sort_values(PAIR, ignore_index=True),
    )


def _evaluation_window(
    data: MovieLensData,
    cutoff: pd.Timestamp,
    end: pd.Timestamp,
    positive_rating: float,
    min_history: int,
) -> EvaluationWindow:
    """Build held-out positives and apply the frozen catalog and per-user exclusions."""
    snapshot = build_snapshot(data, cutoff, positive_rating)
    ratings = data.ratings.loc[data.ratings[TIME].gt(cutoff) & data.ratings[TIME].le(end)]
    tag_count = (data.tags[TIME].gt(cutoff) & data.tags[TIME].le(end)).sum()
    positives = ratings.loc[ratings["rating"].ge(positive_rating), PAIR].drop_duplicates()
    available = positives.merge(snapshot.catalog[[MOVIE, "cold_item"]], on=MOVIE)
    marked = available.merge(snapshot.seen, on=PAIR, how="left", indicator=True)
    targets = marked.loc[marked["_merge"].eq("left_only")].drop(columns="_merge")
    history_sizes = snapshot.positive_ratings.groupby(USER).size()
    targets["positive_history"] = targets[USER].map(history_sizes).fillna(0).astype("int64")
    targets["warm_user"] = targets["positive_history"].ge(min_history)

    return EvaluationWindow(
        snapshot=snapshot,
        end=end,
        rating_count=len(ratings),
        tag_count=int(tag_count),
        positive_count=len(positives),
        unavailable_count=len(positives) - len(available),
        seen_count=len(available) - len(targets),
        targets=targets.sort_values(PAIR, ignore_index=True),
    )


def build_evaluation_windows(
    data: MovieLensData, settings: Mapping[str, Any]
) -> dict[str, EvaluationWindow]:
    """Build validation and test windows against their respective frozen histories."""
    if settings["catalog_policy"] != "first_observed_rating_or_tag":
        raise ValueError("Unsupported catalog policy. Use first_observed_rating_or_tag.")
    positive_rating = settings["positive_rating"]
    if not 0.5 <= positive_rating <= 5.0:
        raise ValueError("positive_rating must be between 0.5 and 5.0")
    min_history = settings["min_positive_history"]
    if not isinstance(min_history, int) or isinstance(min_history, bool) or min_history < 1:
        raise ValueError("min_positive_history must be a positive integer")

    train_end, validation_end = resolve_cutoffs(data.ratings, settings)
    # A nonblank tag can be the final event in the archive.
    dataset_end = pd.concat([data.ratings[TIME], data.tags[TIME]], ignore_index=True).max()
    return {
        "validation": _evaluation_window(data, train_end, validation_end, positive_rating, min_history),
        "test": _evaluation_window(data, validation_end, dataset_end, positive_rating, min_history),
    }


def summarize_window(window: EvaluationWindow) -> dict[str, Any]:
    """Summarize cutoff metadata, exclusions, and held-out cohort support."""
    snapshot = window.snapshot
    targets = window.targets
    tagged = snapshot.tags[MOVIE].nunique()
    known_genre = snapshot.genres[MOVIE].nunique()
    history_start = snapshot.catalog["first_observed"].min()
    cold_targets = targets.loc[targets["cold_item"]]
    cohort_counts = {}
    for name, cohort in (
        ("warm_users", targets.loc[targets["warm_user"]]),
        ("cold_or_sparse_users", targets.loc[~targets["warm_user"]]),
        ("users_with_cold_item_targets", cold_targets),
    ):
        cohort_counts[name] = {
            "users": int(cohort[USER].nunique()),
            "positive_targets": len(cohort),
        }

    return {
        "history_first_event_utc": history_start.isoformat(),
        "history_through_utc": snapshot.cutoff.isoformat(),
        "history_duration_seconds": int((snapshot.cutoff - history_start).total_seconds()),
        "label_end_inclusive_utc": window.end.isoformat(),
        "label_duration_seconds": int((window.end - snapshot.cutoff).total_seconds()),
        "history_ratings": len(snapshot.ratings),
        "history_tags": len(snapshot.tags),
        "history_positive_ratings": len(snapshot.positive_ratings),
        "catalog_movies": len(snapshot.catalog),
        "catalog_movies_with_tags": int(tagged),
        "catalog_movies_with_genres": int(known_genre),
        "catalog_movies_with_titles": int(snapshot.catalog["title"].notna().sum()),
        "catalog_cold_items": int(snapshot.catalog["cold_item"].sum()),
        "label_ratings": window.rating_count,
        "label_tags": window.tag_count,
        "held_out_positives": window.positive_count,
        "positives_outside_catalog": window.unavailable_count,
        "positives_already_seen": window.seen_count,
        "eligible_positive_targets": len(targets),
        "eligible_target_users": int(targets[USER].nunique()),
        "eligible_cold_item_target_movies": int(cold_targets[MOVIE].nunique()),
        "cohorts": cohort_counts,
    }


def build_audit(
    data: MovieLensData,
    spec: ArchiveSpec,
    settings: Mapping[str, Any],
    windows: Mapping[str, EvaluationWindow],
) -> dict[str, Any]:
    """Build a JSON-serializable dataset audit with provenance and cohorts."""
    recorded_settings = dict(settings)
    for name in ("train_end_utc", "validation_end_utc"):
        if recorded_settings[name] is not None:
            recorded_settings[name] = pd.Timestamp(recorded_settings[name]).isoformat()
    return {
        "dataset": {
            "name": spec.name,
            "archive_url": spec.url,
            "documented_snapshot": spec.documented_snapshot,
            "archive_sha256": data.archive_sha256,
            "movies": len(data.movies),
            "ratings": len(data.ratings),
            "rating_users": int(data.ratings[USER].nunique()),
            "tags": len(data.tags),
            "blank_tag_rows_ignored": data.blank_tag_rows,
            "links": len(data.links),
            "movie_genre_pairs": len(data.genres),
        },
        "environment": {"python": python_version(), "pandas": pd.__version__, "PyYAML": version("PyYAML")},
        "evaluation": recorded_settings,
        "windows": {name: summarize_window(window) for name, window in windows.items()},
    }

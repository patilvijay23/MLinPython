"""Exercise the MovieLens data path with small synthetic MovieLens archives."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from src import data_archive
from src.data import build_audit, build_evaluation_windows, load_movielens, resolve_cutoffs
from src.data_archive import ArchiveSpec, prepare_archive, verify_archive


SPEC = ArchiveSpec("ml-fixture", "https://example.invalid/ml-fixture.zip", "2000-01-01", None)
SETTINGS = {
    "train_end_quantile": 0.35,
    "validation_end_quantile": 0.58,
    "train_end_utc": None,
    "validation_end_utc": None,
    "catalog_policy": "first_observed_rating_or_tag",
    "positive_rating": 4.0,
    "min_positive_history": 2,
}


@pytest.fixture
def csv_files():
    return {
        "movies.csv": (
            "movieId,title,genres\n"
            "10,First movie,Action|Comedy|Action\n"
            "20,\"Second, The\",Drama\n"
            "30,,(no genres listed)\n"
            "40,Fourth movie,Comedy\n"
            "50,Fifth movie,Action\n"
            "60,Sixth movie,\n"
            "70,Seventh movie,\n"
        ),
        "ratings.csv": (
            "userId,movieId,rating,timestamp\n"
            "200,30,4.0,40\n"
            "101,10,5.0,10\n"
            "200,20,1.0,10\n"
            "101,20,4.0,20\n"
            "200,10,3.0,20\n"
            "300,60,5.0,20\n"
            "101,30,5.0,30\n"
            "200,50,4.0,30\n"
            "300,40,5.0,30\n"
            "101,40,4.0,40\n"
            "400,70,4.0,40\n"
            "400,20,5.0,40\n"
        ),
        "tags.csv": (
            "userId,movieId,tag,timestamp\n"
            "999,30,\" a, tag \",19\n"
            "300,40,seen,20\n"
            "400,70,   ,10\n"
            "101,30,future tag,35\n"
            "101,60,last tag,45\n"
        ),
        "links.csv": "movieId,imdbId,tmdbId\n10,0012345,42\n20,1234567,\n",
    }


def write_archive(path: Path, files: dict[str, str], *, include_readme: bool = True) -> Path:
    with ZipFile(path, "w") as archive:
        for name, contents in files.items():
            archive.writestr(f"{SPEC.name}/{name}", contents)
        if include_readme:
            archive.writestr(f"{SPEC.name}/README.txt", "Fixture attribution")
    return path


def test_download_verifies_and_reuses_cached_bytes(tmp_path, csv_files, monkeypatch):
    source = write_archive(tmp_path / "source.zip", csv_files).read_bytes()
    digest = sha256(source).hexdigest()
    spec = ArchiveSpec(SPEC.name, SPEC.url, SPEC.documented_snapshot, digest)
    requests = []

    def fetch(url, *, timeout):
        requests.append((url, timeout))
        return BytesIO(source)

    monkeypatch.setattr(data_archive, "urlopen", fetch)
    raw = tmp_path / "raw"
    archive, actual_digest, reused = prepare_archive(raw, spec)
    assert archive.read_bytes() == source
    assert actual_digest == digest
    assert not reused
    assert prepare_archive(raw, spec) == (archive, digest, True)
    assert requests == [(SPEC.url, 30)]
    assert list(raw.iterdir()) == [archive]


def test_bad_download_cleans_stage_and_does_not_publish(tmp_path, csv_files):
    source = write_archive(tmp_path / "source.zip", csv_files)
    spec = ArchiveSpec(SPEC.name, SPEC.url, SPEC.documented_snapshot, "0" * 64)
    raw = tmp_path / "raw"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare_archive(raw, spec, source)
    assert list(raw.iterdir()) == []


def test_archive_checks_members_and_crc(tmp_path, csv_files):
    source = write_archive(tmp_path / "missing.zip", csv_files, include_readme=False)
    with pytest.raises(ValueError, match="README.txt"):
        verify_archive(source, SPEC)

    source = write_archive(tmp_path / "damaged.zip", csv_files)
    source.write_bytes(source.read_bytes().replace(b"Fourth movie", b"Fourth film!"))
    with pytest.raises(ValueError, match="damaged ZIP member"):
        verify_archive(source, SPEC)


def test_loader_preserves_ids_genres_and_missing_metadata(tmp_path, csv_files):
    data = load_movielens(write_archive(tmp_path / "fixture.zip", csv_files), SPEC)
    assert list(data.movies["movieId"]) == [10, 20, 30, 40, 50, 60, 70]
    assert set(data.ratings["userId"]) == {101, 200, 300, 400}
    assert list(data.genres.loc[data.genres["movieId"].eq(10), "genre"]) == ["Action", "Comedy"]
    assert not data.genres["movieId"].isin([30, 60, 70]).any()
    assert pd.isna(data.movies.loc[data.movies["movieId"].eq(30), "title"].item())
    assert data.links.loc[0, "imdbId"] == "0012345"
    assert pd.isna(data.links.loc[1, "tmdbId"])
    assert data.blank_tag_rows == 1
    assert data.tags.loc[0, "tag"] == "a, tag"
    assert str(data.ratings["timestamp"].dt.tz) == "UTC"


@pytest.mark.parametrize(
    ("file", "before", "after", "message"),
    [
        ("movies.csv", "title,genres", "name,genres", "missing required columns"),
        ("movies.csv", "70,Seventh movie,", "60,Seventh movie,", "duplicate movieId"),
        ("movies.csv", "First movie,Action", "First movie,extra,Action", "wrong number of fields"),
        ("ratings.csv", "200,30,4.0,40", "200,30,4.1,40", "half-star"),
        ("ratings.csv", "200,30,4.0,40", "200,30,NaN,40", "half-star"),
        ("ratings.csv", "200,30,4.0,40", "200,30,4.0,yesterday", "timestamp must contain integers"),
        ("ratings.csv", "200,30,4.0,40", "200,30,4.0,9999999999999999999", "out-of-range"),
        ("ratings.csv", "200,30,4.0,40", "200,20,4.0,40", "duplicate userId/movieId"),
        ("tags.csv", "300,40,seen", "300,88,seen", "unknown movieId"),
        ("links.csv", "20,1234567,", "20,external-id,", "digit strings"),
    ],
)
def test_loader_rejects_invalid_records(tmp_path, csv_files, file, before, after, message):
    csv_files[file] = csv_files[file].replace(before, after)
    with pytest.raises(ValueError, match=message):
        load_movielens(write_archive(tmp_path / "fixture.zip", csv_files), SPEC)


def test_global_cutoffs_keep_ties_together_and_can_be_replayed(tmp_path, csv_files):
    data = load_movielens(write_archive(tmp_path / "fixture.zip", csv_files), SPEC)
    train_end, validation_end = resolve_cutoffs(data.ratings, SETTINGS)
    assert train_end == pd.Timestamp(20, unit="s", tz="UTC")
    assert validation_end == pd.Timestamp(30, unit="s", tz="UTC")

    explicit = dict(
        SETTINGS,
        train_end_utc="1969-12-31T19:00:20-05:00",
        validation_end_utc="1970-01-01T00:00:30Z",
    )
    assert resolve_cutoffs(data.ratings, explicit) == (train_end, validation_end)
    with pytest.raises(ValueError, match="must include a UTC offset"):
        resolve_cutoffs(data.ratings, dict(explicit, train_end_utc="1970-01-01T00:00:20"))
    with pytest.raises(ValueError, match="nonempty"):
        resolve_cutoffs(data.ratings, dict(SETTINGS, validation_end_quantile=0.35))


def test_snapshots_and_held_out_cohorts(tmp_path, csv_files):
    data = load_movielens(write_archive(tmp_path / "fixture.zip", csv_files), SPEC)
    windows = build_evaluation_windows(data, SETTINGS)
    validation, test = windows["validation"], windows["test"]
    snapshot = validation.snapshot

    assert list(snapshot.catalog["movieId"]) == [10, 20, 30, 40, 60]
    assert list(snapshot.catalog.loc[snapshot.catalog["cold_item"], "movieId"]) == [30, 40]
    assert list(snapshot.tags["tag"]) == ["a, tag", "seen"]
    assert len(snapshot.ratings) == 5
    assert len(snapshot.positive_ratings) == 3
    assert (200, 20) in set(snapshot.seen.itertuples(index=False, name=None))
    assert (300, 40) in set(snapshot.seen.itertuples(index=False, name=None))
    assert (101, 30) not in set(snapshot.seen.itertuples(index=False, name=None))
    assert validation.rating_count == 3
    assert validation.unavailable_count == 1
    assert validation.seen_count == 1
    assert validation.targets.to_dict("records") == [
        {"userId": 101, "movieId": 30, "cold_item": True, "positive_history": 2, "warm_user": True}
    ]
    assert list(test.targets["userId"]) == [101, 200, 400]
    assert list(test.targets["movieId"]) == [40, 30, 20]
    assert len(test.snapshot.ratings) == 8
    assert test.end == pd.Timestamp(45, unit="s", tz="UTC")

    audit = build_audit(data, SPEC, SETTINGS, windows)
    assert audit["dataset"]["archive_sha256"] == data.archive_sha256
    assert audit["windows"]["test"]["cohorts"]["cold_or_sparse_users"] == {
        "users": 2, "positive_targets": 2
    }
    assert audit["windows"]["validation"]["cohorts"]["users_with_cold_item_targets"] == {
        "users": 1, "positive_targets": 1
    }


def test_future_ratings_and_tags_cannot_change_earlier_snapshot(tmp_path, csv_files):
    changed = deepcopy(csv_files)
    changed["tags.csv"] += "101,50,new tag,21\n"
    changed["ratings.csv"] = changed["ratings.csv"].replace("200,50,4.0,30", "200,50,1.0,30")
    snapshots = []
    for filename, tables in (("original.zip", csv_files), ("changed.zip", changed)):
        data = load_movielens(write_archive(tmp_path / filename, tables), SPEC)
        snapshots.append(build_evaluation_windows(data, SETTINGS)["validation"].snapshot)

    original, changed_snapshot = snapshots
    assert original.cutoff == changed_snapshot.cutoff
    for attribute in ("catalog", "ratings", "tags", "genres", "positive_ratings", "seen"):
        pd.testing.assert_frame_equal(getattr(original, attribute), getattr(changed_snapshot, attribute))


def test_no_tags_or_eligible_targets_still_produce_audit(tmp_path, csv_files):
    csv_files["tags.csv"] = "userId,movieId,tag,timestamp\n"
    data = load_movielens(write_archive(tmp_path / "fixture.zip", csv_files), SPEC)
    windows = build_evaluation_windows(data, SETTINGS)
    audit = build_audit(data, SPEC, SETTINGS, windows)
    assert audit["windows"]["validation"]["eligible_target_users"] == 0
    assert audit["windows"]["validation"]["positives_outside_catalog"] == 3

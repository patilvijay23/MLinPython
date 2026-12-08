"""Acquire and verify the MovieLens archive without extracting it."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
import re
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import Any, Iterator, Mapping
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile
from zlib import error as CompressionError

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"
CSV_FILES = ("movies.csv", "ratings.csv", "tags.csv", "links.csv")


@dataclass(frozen=True)
class ArchiveSpec:
    """Configured dataset identity, source URL, and archive fingerprint."""

    name: str
    url: str
    documented_snapshot: str
    expected_sha256: str | None


def load_config(path: Path) -> dict[str, Any]:
    """Read the project YAML configuration."""
    try:
        with path.open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return config


def configured_path(config_path: Path, config: Mapping[str, Any], key: str) -> Path:
    """Resolve a configured path relative to the YAML file."""
    return config_path.resolve().parent / config["paths"][key]


def archive_spec(config: Mapping[str, Any]) -> ArchiveSpec:
    """Read and validate the configured archive settings."""
    dataset = config["dataset"]
    name = dataset["name"]
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError("dataset.name must be a single archive directory name")
    if sorted(dataset["expected_files"]) != sorted(CSV_FILES):
        raise ValueError(f"dataset.expected_files must list {', '.join(CSV_FILES)}")
    digest = dataset["expected_sha256"]
    if digest is not None and (
        not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest)
    ):
        raise ValueError("dataset.expected_sha256 must be a SHA-256 hex digest or null")
    return ArchiveSpec(name, dataset["archive_url"], str(dataset["documented_snapshot"]), digest)


@contextmanager
def open_verified_archive(path: Path, spec: ArchiveSpec) -> Iterator[tuple[ZipFile, str]]:
    """Open a single archive handle and check its digest, members, and integrity."""
    with path.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
        if spec.expected_sha256 and digest != spec.expected_sha256.lower():
            raise ValueError(
                f"{path.name} SHA-256 mismatch: expected {spec.expected_sha256}, got {digest}"
            )

        handle.seek(0)
        with ExitStack() as stack:
            try:
                archive = stack.enter_context(ZipFile(handle))
                members = archive.namelist()
                for filename in (*CSV_FILES, "README.txt"):
                    member = f"{spec.name}/{filename}"
                    if members.count(member) != 1 or archive.getinfo(member).file_size == 0:
                        raise ValueError(f"{path.name} must contain one nonempty {member}")
                if damaged := archive.testzip():
                    raise ValueError(f"{path.name} has a damaged ZIP member: {damaged}")
            except (BadZipFile, CompressionError, RuntimeError) as error:
                raise ValueError(f"{path.name} is not a valid ZIP archive") from error
            yield archive, digest


def verify_archive(path: Path, spec: ArchiveSpec) -> str:
    """Return the SHA-256 of a verified archive."""
    with open_verified_archive(path, spec) as (_, digest):
        return digest


def prepare_archive(
    raw_directory: Path, spec: ArchiveSpec, source: Path | None = None
) -> tuple[Path, str, bool]:
    """Publish a verified ZIP atomically or reverify and reuse the cached copy."""
    destination = raw_directory / f"{spec.name}.zip"
    if destination.exists():
        return destination, verify_archive(destination, spec), True

    raw_directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".download-", dir=raw_directory) as directory:
        pending = Path(directory) / destination.name
        # Stage local and network sources through the same verification path.
        stream = source.open("rb") if source is not None else urlopen(spec.url, timeout=30)
        with stream, pending.open("wb") as handle:
            copyfileobj(stream, handle)
        digest = verify_archive(pending, spec)
        try:
            destination.hardlink_to(pending)
        except FileExistsError:
            return destination, verify_archive(destination, spec), True
    return destination, digest, False

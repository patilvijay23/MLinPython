"""Build cutoff-safe sparse and frozen dense item representations."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from .data import MOVIE, Snapshot


@dataclass(frozen=True)
class ItemVectors:
    """Sorted original movie IDs, aligned vectors, and representation provenance."""

    movie_ids: np.ndarray
    matrix: np.ndarray | csr_matrix
    metadata: dict[str, Any]


def movie_texts(snapshot: Snapshot, fields: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Build stable labeled texts using only the supplied snapshot's metadata."""
    if not fields or set(fields) - {"title", "genres", "tags"} or len(fields) != len(set(fields)):
        raise ValueError("Metadata fields must be distinct and drawn from title, genres, and tags")
    sources = {
        "genres": snapshot.genres.groupby(MOVIE)["genre"].agg(lambda values: ", ".join(sorted(set(values)))),
        "tags": snapshot.tags.groupby(MOVIE)["tag"].agg(lambda values: ", ".join(sorted(set(values)))),
    }
    movies = snapshot.catalog.sort_values(MOVIE)
    texts = []
    for movie, title in movies[[MOVIE, "title"]].itertuples(index=False, name=None):
        values = {"title": title if isinstance(title, str) else ""}
        values.update({field: source.get(movie, "") for field, source in sources.items()})
        texts.append(". ".join(f"{field}: {values[field]}" for field in fields if values[field]))
    return movies[MOVIE].to_numpy(dtype=np.int64), texts


def sparse_items(snapshot: Snapshot, fields: Sequence[str], method: str = "tfidf") -> ItemVectors:
    """Fit a sparse vectorizer on the cutoff catalog and normalize item rows."""
    movie_ids, texts = movie_texts(snapshot, fields)
    vectorizers = {"tfidf": TfidfVectorizer, "count": CountVectorizer}
    vectorizer = vectorizers[method](token_pattern=r"(?u)\b\w+\b", dtype=np.float32 if method == "tfidf" else np.int64)
    matrix = (
        normalize(vectorizer.fit_transform(texts).astype(np.float32)).tocsr()
        if any(texts) else csr_matrix((len(texts), 0), dtype=np.float32)
    )
    return ItemVectors(movie_ids, matrix, {
        "representation": method, "fields": list(fields), "dimension": matrix.shape[1],
        "scikit-learn": version("scikit-learn"), "normalized": True,
    })


def dense_items(
    snapshot: Snapshot, fields: Sequence[str], settings: dict[str, Any],
    artifact_dir: Path, model_cache: Path,
) -> ItemVectors:
    """Encode with the configured frozen model, caching normalized vectors atomically."""
    movie_ids, texts = movie_texts(snapshot, fields)
    if not settings["l2_normalize"]:
        raise ValueError("Exact cosine retrieval requires normalized item vectors")
    metadata = {
        "representation": "minilm", "fields": list(fields), "model_id": settings["model_id"],
        "revision": settings["revision"], "dimension": settings["expected_dimension"],
        "cutoff": snapshot.cutoff.isoformat(), "normalized": True, "device": settings["device"],
        "batch_size": settings["batch_size"], "preprocessing_version": 1,
        "versions": {name: version(name) for name in ("sentence-transformers", "torch", "transformers", "numpy")},
    }
    fingerprint = json.dumps([metadata, movie_ids.tolist(), texts], ensure_ascii=False, sort_keys=True)
    key = sha256(fingerprint.encode("utf-8")).hexdigest()
    metadata["cache_key"] = key
    path = artifact_dir / f"items-{key}.npz"
    shape = (len(movie_ids), metadata["dimension"])
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as cached:
                matrix = cached["matrix"]
                if np.array_equal(cached["movie_ids"], movie_ids) and matrix.shape == shape and np.isfinite(matrix).all():
                    return ItemVectors(movie_ids, matrix, metadata)
        except (OSError, ValueError, KeyError):
            pass

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        metadata["model_id"], revision=metadata["revision"], device=metadata["device"],
        cache_folder=str(model_cache), model_kwargs={"use_safetensors": True},
    )
    matrix = np.zeros(shape, dtype=np.float32)
    indices = [index for index, value in enumerate(texts) if value]
    if indices:
        matrix[indices] = model.encode(
            [texts[index] for index in indices], batch_size=metadata["batch_size"],
            normalize_embeddings=True, show_progress_bar=False,
        )
    if not np.isfinite(matrix).all():
        raise ValueError("The encoder returned non-finite item vectors")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=artifact_dir) as directory:
        staged = Path(directory) / path.name
        np.savez(staged, movie_ids=movie_ids, matrix=matrix)
        staged.replace(path)
    return ItemVectors(movie_ids, matrix, metadata)

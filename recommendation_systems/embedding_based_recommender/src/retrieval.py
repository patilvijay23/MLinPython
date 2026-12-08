"""Exact cosine retrieval over normalized sparse or dense item vectors."""

import numpy as np
from scipy.sparse import csr_matrix, issparse

from .product_embeddings import ItemVectors


def cosine_order(vectors: ItemVectors, profile: np.ndarray | csr_matrix) -> list[int]:
    """Order by cosine and movie ID, materializing only one score per item."""
    scores = vectors.matrix @ profile.T
    if issparse(scores):
        scores = scores.toarray()
    rows = np.lexsort((vectors.movie_ids, -np.asarray(scores).ravel()))
    return vectors.movie_ids[rows].tolist()


class DenseIndex:
    """Exact inner-product search over normalized dense item vectors."""

    def __init__(self, vectors: ItemVectors, backend: str = "exact_cosine") -> None:
        if issparse(vectors.matrix):
            raise ValueError("Dense search requires dense vectors")
        if backend not in {"exact_cosine", "faiss_flat"}:
            raise ValueError(f"Unsupported dense backend: {backend}")
        self.movie_ids = vectors.movie_ids
        self.matrix = np.ascontiguousarray(vectors.matrix, dtype=np.float32)
        self.index = None
        self.bytes = self.matrix.nbytes + self.movie_ids.nbytes
        if backend == "faiss_flat":
            import faiss

            self.index = faiss.IndexFlatIP(self.matrix.shape[1])
            self.index.add(self.matrix)
            self.bytes += self.matrix.nbytes

    def search(
        self, query: np.ndarray, limit: int, excluded: set[int],
        allowed: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Apply seen and optional genre eligibility before truncating neighbors."""
        if limit < 1 or not len(self.movie_ids):
            return []
        query = np.ascontiguousarray(query, dtype=np.float32).reshape(-1)
        if self.index is None:
            scores = self.matrix @ query
        else:
            values, rows = self.index.search(query[None, :], len(self.movie_ids))
            scores = np.empty(len(self.movie_ids), dtype=np.float32)
            scores[rows[0]] = values[0]
        mask = np.fromiter(
            (movie not in excluded and (allowed is None or movie in allowed) for movie in self.movie_ids),
            dtype=bool, count=len(self.movie_ids),
        )
        ids, scores = self.movie_ids[mask], scores[mask]
        order = np.lexsort((ids, -scores))[:limit]
        return [(int(ids[i]), float(scores[i])) for i in order]


def benchmark_exact(
    vectors: ItemVectors, queries: list[tuple[np.ndarray, set[int]]], limit: int,
) -> dict[str, object]:
    """Warm each backend, then compare latency and top-K overlap on the same queries."""
    from importlib.metadata import version
    from platform import machine, processor
    from time import perf_counter

    import faiss
    from threadpoolctl import threadpool_limits

    if not queries or limit < 1:
        raise ValueError("The benchmark requires queries and a positive limit")
    results = {}
    rankings = {}
    faiss_threads = faiss.omp_get_max_threads()
    try:
        faiss.omp_set_num_threads(1)
        with threadpool_limits(limits=1):
            for backend in ("exact_cosine", "faiss_flat"):
                start = perf_counter()
                index = DenseIndex(vectors, backend)
                build = perf_counter() - start
                index.search(queries[0][0], limit, queries[0][1])
                latencies = []
                rankings[backend] = []
                for query, excluded in queries:
                    start = perf_counter()
                    matches = index.search(query, limit, excluded)
                    latencies.append(perf_counter() - start)
                    rankings[backend].append(dict(matches))
                results[backend] = {
                    "index_build_seconds": build,
                    "index_bytes_estimate": index.bytes,
                    "median_ms": float(np.median(latencies) * 1000),
                    "p95_ms": float(np.percentile(latencies, 95) * 1000),
                }
    finally:
        faiss.omp_set_num_threads(faiss_threads)

    overlaps = []
    max_error = 0.0
    for exact, flat in zip(rankings["exact_cosine"], rankings["faiss_flat"], strict=True):
        common = exact.keys() & flat.keys()
        overlaps.append(len(common) / len(exact) if exact else float(not flat))
        max_error = max(max_error, max((abs(exact[movie] - flat[movie]) for movie in common), default=0))
    return {
        "queries": len(queries), "candidate_count": limit, "threads": 1,
        "architecture": machine(), "processor": processor(), "faiss-cpu": version("faiss-cpu"),
        "mean_top_k_overlap": float(np.mean(overlaps)), "max_common_score_error": max_error,
        "backends": results,
    }

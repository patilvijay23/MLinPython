# Building an Embedding-Based Product Recommender Without Training a Model

*From product embeddings to multi-interest personalization and cross-category discovery using MovieLens.*

This project compares a popularity baseline with recommenders built from movie metadata and users’ rating histories. It uses TF-IDF, a frozen MiniLM encoder, and simple user profiles. The experiments run locally on CPU without training a custom neural recommender.

In the chronological test comparison, popularity led on NDCG@10 for the 29 warm users (0.1350). Cluster-based MiniLM profiles were the strongest embedding method on that metric (0.0356). For the seven warm users with eligible new-genre targets, similarity-ranked exploration reached 6.79% new-genre Recall@10, compared with 5.36% for seeded random exploration. These are offline results from a small educational dataset.

## Reproduce the results

Use Python 3.12 and run these commands from the repository root. The first run downloads the verified MovieLens archive and pinned MiniLM model. It caches the item vectors locally for subsequent runs.

```bash
cd recommendation_systems/embedding_based_recommender
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.download_data
python -m scripts.audit_data
python -m pytest
python -m src.comparison
```

If you already have the official ZIP, run `python -m scripts.download_data --from-file /path/to/ml-latest-small.zip` to verify and cache it. For a CPU-only PyTorch build, install the appropriate build before installing the requirements. [PyTorch installation instructions](https://pytorch.org/get-started/locally/)

To reproduce the retrieval benchmark and figures, open JupyterLab and run all cells in notebook 04. It writes the benchmark JSON used by the renderer.

```bash
jupyter lab notebooks
```

From the same project directory and environment, render the figures, then open notebook 06 in JupyterLab.

```bash
python -m src.visualizations
```

| Output | Contents |
| --- | --- |
| `data/processed/dataset_audit.json` | Verified archive digest, chronological cutoffs, catalog sizes, and cohort support |
| `results/comparison_frozen.json` | Configuration and validation-selected metadata for each experiment |
| `results/comparison_metrics.json` | Validation and test metrics, including discovery and user segments |
| `results/comparison_users.csv` | Local per-user metrics, recommendations, and discovery diagnostics |
| `results/exact_retrieval_benchmark.json` | NumPy and FAISS search agreement, latency, and estimated index size |
| `figures/` | PNG and SVG exports, input provenance, and local recommendation examples |

To run one experiment, use `python -m src.experiments --experiment E1 --window validation`, substituting any ID from E0 through E5. [Configuration](config.yaml) controls cutoff settings, model revision, metadata variants, and output paths. The commands accept `--config /path/to/config.yaml`. Relative paths are resolved from the configuration file.

## Notebooks

| Notebook | Walkthrough |
| --- | --- |
| [01 · Data preparation](notebooks/01_data_preparation.ipynb) | Verify the archive and inspect catalogs, cutoffs, and eligible targets. |
| [02 · Product embeddings](notebooks/02_product_embeddings.ipynb) | Compare count vectors, TF-IDF, and frozen MiniLM with cutoff-safe text. |
| [03 · User embeddings](notebooks/03_user_embeddings.ipynb) | Build mean, rating- and recency-weighted, genre, and cluster profiles. |
| [04 · Candidate retrieval](notebooks/04_candidate_retrieval.ipynb) | Merge candidates across interests and benchmark exact NumPy and FAISS search. |
| [05 · Evaluation](notebooks/05_evaluation.ipynb) | Inspect the frozen comparison, cohort support, and cross-genre discovery. |
| [06 · Results and visualizations](notebooks/06_results_and_visualizations.ipynb) | Review the exported figures, PCA projections, and history-selected examples. |

## Experiments and evaluation

| ID | Item representation | User profile or ranking |
| --- | --- | --- |
| E0 | Historical rating counts | Rank by the count of positive ratings. |
| E1 | TF-IDF | Mean of positively rated item vectors. |
| E2 | Frozen MiniLM | Mean of positively rated item vectors. |
| E3 | Frozen MiniLM | Rating- and recency-weighted mean. |
| E4 | Frozen MiniLM | Separate weighted profiles by genre. |
| E5 | Frozen MiniLM | Separate weighted profiles by seeded K-means cluster. |

Validation uses history through the training cutoff. Test refreshes history through the validation cutoff. User profiles use ratings of at least 4 stars, and all prior ratings and tags mark movies as seen. The first observed rating or tag serves as a catalog availability proxy. Warm users have at least three historical positive ratings and at least one eligible target.

For E1–E5, the comparison selects title and genres with or without cutoff-observed tags using warm validation NDCG@10. It records the selected metadata before scoring test. Earlier exploratory runs used the same test window. The discovery comparison uses fixed candidate budgets for preferred genres, seeded random unexplored genres, and similarity-ranked unexplored genres. It measures offline relevance and provides no estimate of purchase propensity or retail impact.

## Dataset and attribution

This project uses **MovieLens `ml-latest-small`**, provided by GroupLens Research at the University of Minnesota. The September 26, 2018 development snapshot contains 100,836 ratings and 3,683 tag applications across 9,742 movies and includes `movies.csv`, `ratings.csv`, `tags.csv`, and `links.csv`. The downloader verifies the archive against the SHA-256 pinned in `config.yaml`. [GroupLens dataset page](https://grouplens.org/datasets/movielens/) · [MovieLens dataset README](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html) · [Independent checksum record](https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/url_checksums/movielens.txt)

**Citation.** F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems 5(4), Article 19. [DOI 10.1145/2827872](https://doi.org/10.1145/2827872)

The source code is covered by the repository’s MIT license. The MovieLens data and derived outputs are subject to GroupLens’s separate terms, which require permission for commercial or revenue-bearing use. Raw data, model caches, per-user outputs, and generated figures are kept out of Git. [Repository license](../../LICENSE) · [MovieLens usage terms](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html)

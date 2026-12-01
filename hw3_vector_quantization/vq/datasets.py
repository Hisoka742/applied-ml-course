"""Three datasets with the same shape: random vectors, text embeddings and synthetic clusters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import train_test_split

# DBpedia-14: Wikipedia abstracts of 14 non-overlapping ontology classes (Company, Artist, Plant, ...).
DBPEDIA_REPOSITORY = "fancyzhx/dbpedia_14"
DBPEDIA_FILE = "dbpedia_14/test-00000-of-00001.parquet"
TEXT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# Pinned model version, so that the embeddings are reproducible.
TEXT_MODEL_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"


@dataclass(frozen=True)
class VectorDataset:
    name: str
    vectors: np.ndarray
    # Topic or cluster of every vector; None when the data has no cluster structure by construction.
    labels: np.ndarray | None

    @property
    def n_clusters(self) -> int | None:
        return None if self.labels is None else int(np.unique(self.labels).size)


@dataclass(frozen=True)
class DatasetSplit:
    train: np.ndarray
    test: np.ndarray


def load_text_embeddings(root: Path, per_class: int, seed: int) -> VectorDataset:
    """Sentence embeddings of DBpedia-14 abstracts, ``per_class`` per class, cached in ``root``.

    Texts of different ontology classes are about different things, so their
    embeddings form clusters by construction. Embeddings are L2-normalized,
    as the model is trained for cosine similarity.
    """
    cache = root / f"dbpedia_minilm_{per_class}_{seed}.npz"
    if not cache.exists():
        # Imported lazily: the model and the raw texts are needed only once, to build the cache.
        from huggingface_hub import hf_hub_download
        from sentence_transformers import SentenceTransformer

        path = root / DBPEDIA_FILE
        if not path.exists():
            hf_hub_download(DBPEDIA_REPOSITORY, DBPEDIA_FILE, repo_type="dataset", local_dir=root)
        articles = pd.read_parquet(path).groupby("label").sample(n=per_class, random_state=seed)
        texts = (articles["title"].str.strip() + ". " + articles["content"].str.strip()).tolist()
        model = SentenceTransformer(TEXT_MODEL_NAME, device="cpu", revision=TEXT_MODEL_REVISION)
        embeddings = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        np.savez(cache, vectors=embeddings.astype(np.float32), labels=articles["label"].to_numpy())
    stored = np.load(cache)
    return VectorDataset("text embeddings", stored["vectors"], stored["labels"])


def make_random_vectors(n_vectors: int, dim: int, seed: int) -> VectorDataset:
    """Standard Gaussian vectors: no structure at all, the hardest case for quantization."""
    rng = np.random.default_rng(seed)
    return VectorDataset("random vectors", rng.standard_normal((n_vectors, dim)).astype(np.float32), None)


def make_synthetic_clusters(
    n_vectors: int, dim: int, n_clusters: int, noise_std: float, seed: int
) -> VectorDataset:
    """Random Gaussian cluster centres plus isotropic Gaussian noise of ``noise_std`` per coordinate."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_clusters, dim))
    labels = rng.integers(n_clusters, size=n_vectors)
    vectors = centres[labels] + noise_std * rng.standard_normal((n_vectors, dim))
    return VectorDataset("synthetic clusters", vectors.astype(np.float32), labels)


def split_dataset(dataset: VectorDataset, test_share: float, seed: int) -> DatasetSplit:
    """Codebooks are learned on the train part, the representation error is reported on the test part."""
    train, test = train_test_split(dataset.vectors, test_size=test_share, random_state=seed)
    return DatasetSplit(train=train, test=test)


def cluster_structure(dataset: VectorDataset, n_clusters: int, seed: int) -> dict[str, float]:
    """Numbers that show whether the data is clustered.

    - ``kmeans_relative_error``: share of variance k-means with ``n_clusters`` centres leaves unexplained;
    - ``silhouette``: silhouette of the true labels (of the k-means labels when there are none);
    - ``kmeans_ari``: agreement of k-means clusters with the true labels;
    - ``pca10_variance``: share of variance in the first 10 principal components.
    """
    vectors = dataset.vectors.astype(np.float64)
    kmeans = KMeans(n_clusters=n_clusters, n_init=3, random_state=seed).fit(vectors)
    total_variance = float(((vectors - vectors.mean(axis=0)) ** 2).sum())
    labels = kmeans.labels_ if dataset.labels is None else dataset.labels
    return {
        "kmeans_relative_error": float(kmeans.inertia_) / total_variance,
        "silhouette": float(silhouette_score(vectors, labels, random_state=seed, sample_size=2000)),
        "kmeans_ari": (
            float("nan") if dataset.labels is None else adjusted_rand_score(dataset.labels, kmeans.labels_)
        ),
        "pca10_variance": float(PCA(n_components=10).fit(vectors).explained_variance_ratio_.sum()),
    }

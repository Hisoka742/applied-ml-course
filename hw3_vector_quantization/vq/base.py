"""Common model of the three quantizers and helpers they share.

All three methods represent a vector as a sum of one codeword from each of
``M`` codebooks: ``x ≈ C_1[i_1] + ... + C_M[i_M]``. They differ in which
coordinates a codebook may use (product: disjoint blocks, additive: all
coordinates, tree: coordinates of the tree edges at its vertex) and therefore
in how hard it is to find the codes ``i_1, ..., i_M``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Self

import numpy as np
from scipy import linalg, sparse
from sklearn.cluster import KMeans

from vq.metrics import relative_error, squared_errors


class Quantizer(ABC):
    def __init__(self, n_codebooks: int, codebook_size: int, seed: int, tolerance: float = 0.0) -> None:
        self.n_codebooks = n_codebooks
        self.codebook_size = codebook_size
        self.seed = seed
        # Iterative methods stop when an iteration improves the training error by less than this share.
        self.tolerance = tolerance
        # Shape (n_codebooks, codebook_size, dim); zeros where a codebook does not use a coordinate.
        self.codebooks: np.ndarray | None = None
        # Relative error on the training vectors after initialization and after every iteration.
        self.history: list[float] = []

    @property
    def n_bits(self) -> int:
        """Code length of one vector."""
        return self.n_codebooks * int(math.log2(self.codebook_size))

    @abstractmethod
    def fit(self, vectors: np.ndarray) -> Self:
        """Learns codebooks on ``vectors``."""

    @abstractmethod
    def encode(self, vectors: np.ndarray) -> np.ndarray:
        """Codes of shape ``(n, n_codebooks)``."""

    def decode(self, codes: np.ndarray) -> np.ndarray:
        codebooks = self.fitted_codebooks()
        reconstructed = np.zeros((len(codes), codebooks.shape[2]))
        for index, codebook in enumerate(codebooks):
            reconstructed += codebook[codes[:, index]]
        return reconstructed

    def reconstruct(self, vectors: np.ndarray) -> np.ndarray:
        return self.decode(self.encode(vectors))

    def fitted_codebooks(self) -> np.ndarray:
        if self.codebooks is None:
            raise RuntimeError(f"{type(self).__name__} is not fitted.")
        return self.codebooks

    def _record(self, vectors: np.ndarray, codes: np.ndarray) -> None:
        self.history.append(relative_error(vectors, self.decode(codes)))

    def _converged(self) -> bool:
        previous, current = self.history[-2:]
        return previous - current < self.tolerance * previous

    def _keep_better_codes(self, vectors: np.ndarray, old: np.ndarray, new: np.ndarray) -> np.ndarray:
        """Per vector, the codes with the smaller error, so that training never makes the error worse."""
        better = squared_errors(vectors, self.decode(new)) < squared_errors(vectors, self.decode(old))
        return np.where(better[:, None], new, old)


def kmeans(vectors: np.ndarray, n_clusters: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Centres and labels of k-means with one k-means++ initialization."""
    model = KMeans(n_clusters=n_clusters, n_init=1, random_state=seed).fit(vectors)
    return model.cluster_centers_.astype(np.float64), model.labels_.astype(np.int64)


def one_hot_codes(codes: np.ndarray, codebook_size: int) -> sparse.csr_matrix:
    """Sparse ``(n, n_codebooks * codebook_size)`` matrix with a one for every used codeword."""
    n_vectors, n_codebooks = codes.shape
    columns = (codes + codebook_size * np.arange(n_codebooks)).ravel()
    rows = np.repeat(np.arange(n_vectors), n_codebooks)
    values = np.ones(n_vectors * n_codebooks)
    return sparse.csr_matrix((values, (rows, columns)), shape=(n_vectors, n_codebooks * codebook_size))


def least_squares_codewords(
    design: sparse.csr_matrix, targets: np.ndarray, ridge: float
) -> tuple[np.ndarray, np.ndarray]:
    """Codewords minimizing ``||targets - design @ W||^2 + ridge * ||W||^2`` for fixed codes.

    Returns ``W`` and the Gram matrix ``design^T design`` without the ridge.
    The ridge only makes the system solvable: a sum of codewords does not
    change if a constant is moved from one codebook to another, and unused
    codewords have no data at all.
    """
    gram = (design.T @ design).toarray()
    rhs = design.T @ targets.astype(np.float64)
    weights = linalg.solve(gram + ridge * np.eye(len(gram)), rhs, assume_a="pos")
    return weights, gram

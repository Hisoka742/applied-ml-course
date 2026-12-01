"""Product quantization (Jégou et al., 2011)."""

from __future__ import annotations

from typing import Self

import numpy as np

from vq.base import Quantizer, kmeans


class ProductQuantizer(Quantizer):
    """Coordinates are split into ``M`` disjoint blocks, every block is quantized by its own k-means.

    Encoding is exact and cheap (an independent nearest-centroid search per
    block), but the blocks cannot share information: correlations between
    coordinates of different blocks are lost.
    """

    def __init__(self, n_codebooks: int, codebook_size: int, seed: int) -> None:
        super().__init__(n_codebooks, codebook_size, seed)
        # Coordinates of every codebook.
        self.blocks: list[np.ndarray] = []

    def fit(self, vectors: np.ndarray) -> Self:
        dim = vectors.shape[1]
        self.blocks = np.array_split(np.arange(dim), self.n_codebooks)
        self.codebooks = np.zeros((self.n_codebooks, self.codebook_size, dim))
        for index, block in enumerate(self.blocks):
            centres, _ = kmeans(vectors[:, block], self.codebook_size, self.seed + index)
            self.codebooks[index][:, block] = centres
        self.history = []
        self._record(vectors, self.encode(vectors))
        return self

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        codebooks = self.fitted_codebooks()
        codes = np.empty((len(vectors), self.n_codebooks), dtype=np.int64)
        for index, block in enumerate(self.blocks):
            centres = codebooks[index][:, block]
            # argmin ||x - c||^2 = argmin (||c||^2 - 2 <x, c>)
            distances = (centres**2).sum(axis=1) - 2.0 * vectors[:, block] @ centres.T
            codes[:, index] = distances.argmin(axis=1)
        return codes

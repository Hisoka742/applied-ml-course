"""Additive quantization (Babenko & Lempitsky, 2014)."""

from __future__ import annotations

from typing import Self

import numpy as np

from vq.base import Quantizer, kmeans, least_squares_codewords, one_hot_codes


class AdditiveQuantizer(Quantizer):
    """Every codebook spans all coordinates: ``x ≈ C_1[i_1] + ... + C_M[i_M]``.

    This is the most expressive of the three models, but finding the best
    codes is a fully connected discrete problem (NP-hard in general), so it
    is solved approximately by beam search.

    Training alternates two steps, as in the paper:

    1. codebooks are the least-squares solution for the current codes;
    2. codes are re-encoded with beam search; a vector keeps its old codes if
       beam search did not find better ones, so the training error never grows.

    Initialization is residual quantization: k-means on the residuals left by
    the previous codebooks. The beam search goes through the codebooks in a
    fixed order (the paper allows any order); this avoids duplicate
    hypotheses and is enough for the experiments here.
    """

    def __init__(
        self,
        n_codebooks: int,
        codebook_size: int,
        seed: int,
        beam_width: int = 16,
        n_iterations: int = 10,
        tolerance: float = 1e-3,
        ridge: float = 1e-3,
        batch_size: int = 256,
    ) -> None:
        super().__init__(n_codebooks, codebook_size, seed, tolerance)
        self.beam_width = beam_width
        self.n_iterations = n_iterations
        self.ridge = ridge
        self.batch_size = batch_size

    def fit(self, vectors: np.ndarray) -> Self:
        vectors = vectors.astype(np.float64)
        codes = self._initialize(vectors)
        self.history = []
        self._record(vectors, codes)
        for _ in range(self.n_iterations):
            self._update_codebooks(vectors, codes)
            codes = self._keep_better_codes(vectors, codes, self.encode(vectors))
            self._record(vectors, codes)
            if self._converged():
                break
        return self

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        codebooks = self.fitted_codebooks()
        flat = codebooks.reshape(-1, codebooks.shape[2])
        # Inner products of all codeword pairs make the error of a partial sum updatable in O(1).
        codeword_gram = flat @ flat.T
        return np.concatenate(
            [
                self._beam_search(vectors[start : start + self.batch_size], flat, codeword_gram)
                for start in range(0, len(vectors), self.batch_size)
            ]
        )

    def _initialize(self, vectors: np.ndarray) -> np.ndarray:
        residuals = vectors.copy()
        self.codebooks = np.zeros((self.n_codebooks, self.codebook_size, vectors.shape[1]))
        codes = np.empty((len(vectors), self.n_codebooks), dtype=np.int64)
        for index in range(self.n_codebooks):
            centres, labels = kmeans(residuals, self.codebook_size, self.seed + index)
            self.codebooks[index] = centres
            codes[:, index] = labels
            residuals -= centres[labels]
        return codes

    def _update_codebooks(self, vectors: np.ndarray, codes: np.ndarray) -> None:
        design = one_hot_codes(codes, self.codebook_size)
        weights, _ = least_squares_codewords(design, vectors, self.ridge)
        self.codebooks = weights.reshape(self.n_codebooks, self.codebook_size, -1)

    def _beam_search(self, vectors: np.ndarray, flat: np.ndarray, codeword_gram: np.ndarray) -> np.ndarray:
        """Keeps the ``beam_width`` best partial codes after adding every codebook.

        Up to the constant ``||x||^2``, adding codeword ``c`` to a partial sum
        ``s`` changes the error by ``||c||^2 - 2 <x, c> + 2 <s, c>``. Scores are
        kept in float32: it halves the memory traffic, the most expensive part.
        """
        size = self.codebook_size
        n_vectors = len(vectors)
        unary = ((flat**2).sum(axis=1)[None, :] - 2.0 * vectors @ flat.T).astype(np.float32)
        codes = np.zeros((n_vectors, 1, 0), dtype=np.int64)
        scores = np.zeros((n_vectors, 1), dtype=np.float32)
        for index in range(self.n_codebooks):
            block = slice(index * size, (index + 1) * size)
            # <s, c> for the codewords c of this codebook: Gram rows of the codewords chosen so far.
            chosen = codes + size * np.arange(index)
            cross = codeword_gram[:, block].astype(np.float32)[chosen].sum(axis=2)
            candidates = (scores[:, :, None] + unary[:, None, block] + 2.0 * cross).reshape(n_vectors, -1)
            width = min(self.beam_width, candidates.shape[1])
            best = np.argpartition(candidates, width - 1, axis=1)[:, :width]
            parents, words = np.divmod(best, size)
            scores = np.take_along_axis(candidates, best, axis=1)
            codes = np.concatenate(
                [np.take_along_axis(codes, parents[:, :, None], axis=1), words[:, :, None]], axis=2
            )
        winner = scores.argmin(axis=1)
        return codes[np.arange(n_vectors), winner]

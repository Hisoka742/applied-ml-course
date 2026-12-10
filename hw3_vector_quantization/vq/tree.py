"""Tree quantization (Babenko & Lempitsky, 2015)."""

from __future__ import annotations

from typing import Self

import numpy as np

from vq.base import Quantizer, kmeans, least_squares_codewords, one_hot_codes


def chain_tree(n_vertices: int) -> np.ndarray:
    """Parents of a path ``0 - 1 - ... - (n - 1)`` rooted at 0 (the root's parent is -1)."""
    return np.arange(n_vertices) - 1


class TreeQuantizer(Quantizer):
    """Codebooks are tree vertices, every coordinate belongs to exactly one tree edge.

    A codebook is non-zero only on the coordinates of the edges at its vertex,
    so every coordinate is the sum of codewords of the two codebooks at the
    ends of its edge. The error then splits into a sum of pairwise terms over
    the tree edges, and the best codes are found *exactly* by dynamic
    programming (min-sum message passing from the leaves to the root): the
    model sits between product quantization (no shared coordinates, exact
    encoding) and additive quantization (all coordinates shared, approximate
    encoding).

    Training alternates three steps, each of which cannot increase the error:

    1. coordinates and codebooks: for the current codes, the least-squares
       codewords of every edge are fitted to every coordinate, and each
       coordinate moves to the edge that fits it best;
    2. codes: exact encoding by dynamic programming.

    Simplification compared with the paper: the tree is fixed (a path by
    default) instead of being learned.
    """

    def __init__(
        self,
        n_codebooks: int,
        codebook_size: int,
        seed: int,
        parents: np.ndarray | None = None,
        n_iterations: int = 10,
        tolerance: float = 1e-3,
        ridge: float = 1e-3,
        batch_size: int = 64,
    ) -> None:
        super().__init__(n_codebooks, codebook_size, seed, tolerance)
        if n_codebooks < 2:
            raise ValueError("A tree needs at least two codebooks.")
        self.parents = chain_tree(n_codebooks) if parents is None else np.asarray(parents)
        if self.parents[0] != -1 or np.any(self.parents[1:] >= np.arange(1, n_codebooks)):
            raise ValueError("Vertex 0 must be the root and every parent must precede its child.")
        self.n_iterations = n_iterations
        self.ridge = ridge
        self.batch_size = batch_size
        # Edge v - 1 connects vertex v with its parent; edge of every coordinate.
        self.coordinate_edges = np.zeros(0, dtype=np.int64)

    @property
    def edges(self) -> list[tuple[int, int]]:
        """(parent, child) pairs; edge ``e`` ends at vertex ``e + 1``."""
        return [(int(self.parents[child]), child) for child in range(1, self.n_codebooks)]

    def fit(self, vectors: np.ndarray) -> Self:
        vectors = vectors.astype(np.float64)
        rng = np.random.default_rng(self.seed)
        dim = vectors.shape[1]
        # Start with equally sized random groups of coordinates.
        self.coordinate_edges = np.empty(dim, dtype=np.int64)
        for edge, group in enumerate(np.array_split(rng.permutation(dim), len(self.edges))):
            self.coordinate_edges[group] = edge
        codes = self._initial_codes(vectors)
        self._update_codebooks(vectors, codes)
        self.history = []
        self._record(vectors, codes)
        for _ in range(self.n_iterations):
            # Also refits the codebooks to the current codes.
            self._reassign_coordinates(vectors, codes)
            codes = self._keep_better_codes(vectors, codes, self.encode(vectors))
            self._record(vectors, codes)
            if self._converged():
                break
        return self

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        self.fitted_codebooks()
        return np.concatenate(
            [
                self._dynamic_programming(vectors[start : start + self.batch_size])
                for start in range(0, len(vectors), self.batch_size)
            ]
        )

    def _coordinates(self, edge: int) -> np.ndarray:
        return np.flatnonzero(self.coordinate_edges == edge)

    def _initial_codes(self, vectors: np.ndarray) -> np.ndarray:
        """Residual k-means: every codebook clusters what the previous ones left on its coordinates."""
        residuals = vectors.copy()
        codes = np.empty((len(vectors), self.n_codebooks), dtype=np.int64)
        for vertex in range(self.n_codebooks):
            incident = [edge for edge, ends in enumerate(self.edges) if vertex in ends]
            coordinates = np.flatnonzero(np.isin(self.coordinate_edges, incident))
            centres, labels = kmeans(residuals[:, coordinates], self.codebook_size, self.seed + vertex)
            codes[:, vertex] = labels
            residuals[:, coordinates] -= centres[labels]
        return codes

    def _update_codebooks(self, vectors: np.ndarray, codes: np.ndarray) -> None:
        # Coordinates of different edges do not share parameters, so every edge is an independent problem.
        self.codebooks = np.zeros((self.n_codebooks, self.codebook_size, vectors.shape[1]))
        for edge, (parent, child) in enumerate(self.edges):
            coordinates = self._coordinates(edge)
            if coordinates.size == 0:
                continue
            design = one_hot_codes(codes[:, [parent, child]], self.codebook_size)
            weights, _ = least_squares_codewords(design, vectors[:, coordinates], self.ridge)
            self.codebooks[parent][:, coordinates] = weights[: self.codebook_size]
            self.codebooks[child][:, coordinates] = weights[self.codebook_size :]

    def _reassign_coordinates(self, vectors: np.ndarray, codes: np.ndarray) -> None:
        """Moves every coordinate to the edge with the smallest least-squares error for the current codes."""
        n_edges = len(self.edges)
        errors = np.empty((n_edges, vectors.shape[1]))
        fits = []
        for edge in range(n_edges):
            parent, child = self.edges[edge]
            design = one_hot_codes(codes[:, [parent, child]], self.codebook_size)
            weights, gram = least_squares_codewords(design, vectors, self.ridge)
            projections = design.T @ vectors
            # ||x_d - B w_d||^2 = ||x_d||^2 - 2 w_d^T B^T x_d + w_d^T B^T B w_d for every coordinate d.
            errors[edge] = (
                (vectors**2).sum(axis=0)
                - 2.0 * (weights * projections).sum(axis=0)
                + (weights * (gram @ weights)).sum(axis=0)
            )
            fits.append(weights)
        self.coordinate_edges = errors.argmin(axis=0)
        self.codebooks = np.zeros((self.n_codebooks, self.codebook_size, vectors.shape[1]))
        for edge, (parent, child) in enumerate(self.edges):
            coordinates = self._coordinates(edge)
            self.codebooks[parent][:, coordinates] = fits[edge][: self.codebook_size, coordinates]
            self.codebooks[child][:, coordinates] = fits[edge][self.codebook_size :, coordinates]

    def _dynamic_programming(self, vectors: np.ndarray) -> np.ndarray:
        """Exact codes: min-sum messages from the leaves to the root, then backtracking.

        For edge (p, v) and codes (k_p, k_v) the error on its coordinates is,
        up to a constant, ``||a||^2 + ||b||^2 + 2 <a, b> - 2 <x, a> - 2 <x, b>``
        with ``a = C_p[k_p]`` and ``b = C_v[k_v]`` restricted to these coordinates.
        """
        # float32 halves the memory traffic of the (n, K, K) cost tables, the most expensive part.
        codebooks = self.fitted_codebooks().astype(np.float32)
        vectors = vectors.astype(np.float32)
        n_vectors = len(vectors)
        # Sum of messages a vertex received from its children, for each of its codewords.
        received = np.zeros((self.n_codebooks, n_vectors, self.codebook_size), dtype=np.float32)
        best_child_code: dict[int, np.ndarray] = {}
        for edge in reversed(range(len(self.edges))):
            parent, child = self.edges[edge]
            coordinates = self._coordinates(edge)
            parent_words = codebooks[parent][:, coordinates]
            child_words = codebooks[child][:, coordinates]
            part = vectors[:, coordinates]
            parent_term = (parent_words**2).sum(axis=1) - 2.0 * part @ parent_words.T
            child_term = (child_words**2).sum(axis=1) - 2.0 * part @ child_words.T + received[child]
            cost = parent_term[:, :, None] + child_term[:, None, :] + 2.0 * (parent_words @ child_words.T)
            best_child_code[child] = cost.argmin(axis=2)
            received[parent] += np.take_along_axis(cost, best_child_code[child][:, :, None], axis=2)[:, :, 0]

        codes = np.empty((n_vectors, self.n_codebooks), dtype=np.int64)
        codes[:, 0] = received[0].argmin(axis=1)
        rows = np.arange(n_vectors)
        for child in range(1, self.n_codebooks):
            codes[:, child] = best_child_code[child][rows, codes[:, self.parents[child]]]
        return codes

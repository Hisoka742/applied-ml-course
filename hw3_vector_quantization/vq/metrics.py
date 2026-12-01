"""Representation error of quantized vectors."""

from __future__ import annotations

import numpy as np


def squared_errors(vectors: np.ndarray, reconstructed: np.ndarray) -> np.ndarray:
    """Squared L2 error of every vector."""
    return ((vectors.astype(np.float64) - reconstructed) ** 2).sum(axis=1)


def relative_error(vectors: np.ndarray, reconstructed: np.ndarray) -> float:
    """Total squared error divided by the total variance of ``vectors``.

    0 means exact reconstruction, 1 means the quantizer is as good as replacing
    every vector by the mean. Unlike MSE, it is comparable between datasets of
    different scale.
    """
    centred = vectors.astype(np.float64) - vectors.mean(axis=0)
    return float(squared_errors(vectors, reconstructed).sum() / (centred**2).sum())


def gaussian_distortion_bound(n_bits: float, dim: int) -> float:
    """Shannon lower bound on the relative error of any ``n_bits`` code for isotropic Gaussian vectors.

    By the rate-distortion function of a Gaussian source, ``R`` bits per
    coordinate cannot give a distortion below ``2^(-2R)`` of the variance.
    """
    return float(2.0 ** (-2.0 * n_bits / dim))

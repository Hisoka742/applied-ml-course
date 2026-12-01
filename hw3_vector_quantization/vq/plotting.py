"""Plots shared by all datasets and methods."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.decomposition import PCA

from vq.datasets import VectorDataset
from vq.experiments import METHODS, RunResult
from vq.metrics import gaussian_distortion_bound

METHOD_COLOURS = {"PQ": "tab:blue", "AQ": "tab:orange", "TQ": "tab:green"}


def plot_datasets(datasets: Sequence[VectorDataset], n_points: int, seed: int) -> Figure:
    """First two principal components of every dataset, coloured by cluster or topic."""
    figure, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4.4))
    rng = np.random.default_rng(seed)
    for ax, dataset in zip(axes, datasets, strict=True):
        shown = rng.choice(len(dataset.vectors), size=min(n_points, len(dataset.vectors)), replace=False)
        projection = PCA(n_components=2, random_state=seed).fit(dataset.vectors)
        points = projection.transform(dataset.vectors[shown])
        if dataset.labels is None:
            ax.scatter(points[:, 0], points[:, 1], color="grey", s=4, alpha=0.6)
        else:
            ax.scatter(points[:, 0], points[:, 1], c=dataset.labels[shown], cmap="tab20", s=4, alpha=0.6)
        explained = projection.explained_variance_ratio_.sum()
        ax.set_title(f"{dataset.name}\n(2 components explain {explained:.0%} of variance)")
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
    figure.tight_layout()
    return figure


def plot_error_vs_bits(frame: pd.DataFrame, dim: int, gaussian_datasets: Sequence[str]) -> Figure:
    """Test (solid) and train (dashed) relative error against code length, one panel per dataset.

    The Shannon bound is drawn only for ``gaussian_datasets``, where it applies.
    """
    datasets = frame["dataset"].unique()
    figure, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4.2))
    for ax, dataset in zip(axes, datasets, strict=True):
        part = frame[frame["dataset"] == dataset]
        for method in METHODS:
            rows = part[part["method"] == method].sort_values("bits")
            colour = METHOD_COLOURS[method]
            ax.plot(rows["bits"], rows["test_error"], marker="o", color=colour, label=method)
            ax.plot(rows["bits"], rows["train_error"], marker=".", linestyle="--", color=colour, alpha=0.6)
        bits = np.sort(part["bits"].unique())
        if dataset in gaussian_datasets:
            bound = [gaussian_distortion_bound(int(value), dim) for value in bits]
            ax.plot(bits, bound, color="grey", linestyle=":", label="Shannon bound")
        ax.set_xscale("log", base=2)
        ax.set_xticks(bits, [str(value) for value in bits])
        ax.set_title(f"{dataset} (solid: test, dashed: train)")
        ax.set_xlabel("bits per vector")
        ax.set_ylabel("relative error")
        ax.grid(alpha=0.3)
        ax.legend()
    figure.tight_layout()
    return figure


def plot_convergence(results: Sequence[RunResult]) -> Figure:
    """Training error of the iterative methods by iteration (iteration 0 is the initialization)."""
    datasets = list(dict.fromkeys(result.dataset for result in results))
    figure, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 3.8))
    for ax, dataset in zip(axes, datasets, strict=True):
        for result in results:
            if result.dataset == dataset:
                history = result.quantizer.history
                ax.plot(
                    range(len(history)),
                    history,
                    marker="o",
                    color=METHOD_COLOURS[result.method],
                    label=result.method,
                )
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.set_title(dataset)
        ax.set_xlabel("iteration")
        ax.set_ylabel("train relative error")
        ax.grid(alpha=0.3)
        ax.legend()
    figure.tight_layout()
    return figure

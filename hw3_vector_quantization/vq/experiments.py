"""Runs every quantizer on every dataset and collects errors and timings."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pandas as pd

from vq.additive import AdditiveQuantizer
from vq.base import Quantizer
from vq.datasets import DatasetSplit
from vq.metrics import gaussian_distortion_bound, relative_error
from vq.product import ProductQuantizer
from vq.tree import TreeQuantizer

QuantizerFactory = Callable[[int, int, int], Quantizer]

METHODS: dict[str, QuantizerFactory] = {
    "PQ": ProductQuantizer,
    "AQ": AdditiveQuantizer,
    "TQ": TreeQuantizer,
}


@dataclass(frozen=True)
class RunResult:
    dataset: str
    method: str
    quantizer: Quantizer
    train_error: float
    test_error: float
    fit_seconds: float
    encode_ms_per_1k: float


def run_one(
    dataset_name: str, method: str, split: DatasetSplit, n_codebooks: int, codebook_size: int, seed: int
) -> RunResult:
    quantizer = METHODS[method](n_codebooks, codebook_size, seed)
    start = time.perf_counter()
    quantizer.fit(split.train)
    fit_seconds = time.perf_counter() - start

    start = time.perf_counter()
    test_codes = quantizer.encode(split.test)
    encode_seconds = time.perf_counter() - start
    return RunResult(
        dataset=dataset_name,
        method=method,
        quantizer=quantizer,
        train_error=relative_error(split.train, quantizer.reconstruct(split.train)),
        test_error=relative_error(split.test, quantizer.decode(test_codes)),
        fit_seconds=fit_seconds,
        encode_ms_per_1k=1000.0 * encode_seconds / len(split.test) * 1000.0,
    )


def run_grid(
    splits: dict[str, DatasetSplit],
    n_codebooks_grid: Sequence[int],
    codebook_size: int,
    seed: int,
    methods: Sequence[str] = tuple(METHODS),
) -> list[RunResult]:
    return [
        run_one(name, method, split, n_codebooks, codebook_size, seed)
        for name, split in splits.items()
        for n_codebooks in n_codebooks_grid
        for method in methods
    ]


def results_frame(results: Sequence[RunResult]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dataset": result.dataset,
            "method": result.method,
            "n_codebooks": result.quantizer.n_codebooks,
            "bits": result.quantizer.n_bits,
            "train_error": result.train_error,
            "test_error": result.test_error,
            "fit_seconds": result.fit_seconds,
            "encode_ms_per_1k": result.encode_ms_per_1k,
        }
        for result in results
    )


def error_table(frame: pd.DataFrame, dim: int) -> pd.DataFrame:
    """Test relative error: datasets and code lengths in rows, methods in columns.

    The last column is the Shannon bound for Gaussian data of the same dimension.
    """
    table = frame.pivot_table(index=["dataset", "bits"], columns="method", values="test_error")
    table = table[[method for method in METHODS if method in table.columns]]
    table["Gaussian bound"] = [gaussian_distortion_bound(bits, dim) for _, bits in table.index]
    return table

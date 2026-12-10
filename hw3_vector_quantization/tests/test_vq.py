import itertools

import numpy as np
import pytest

from vq.additive import AdditiveQuantizer
from vq.datasets import make_random_vectors, make_synthetic_clusters, split_dataset
from vq.metrics import gaussian_distortion_bound, relative_error, squared_errors
from vq.product import ProductQuantizer
from vq.tree import TreeQuantizer


# Encoding scores are float32, hence rtol=1e-5 when comparing with brute force.
def brute_force_codes(quantizer, vectors):
    """Best codes by enumerating every combination: feasible only for tiny codebooks."""
    size, count = quantizer.codebook_size, quantizer.n_codebooks
    candidates = np.array(list(itertools.product(range(size), repeat=count)))
    best = []
    for vector in vectors:
        errors = squared_errors(
            np.repeat(vector[None], len(candidates), axis=0), quantizer.decode(candidates)
        )
        best.append(errors.min())
    return np.array(best)


@pytest.fixture
def small_vectors():
    return make_synthetic_clusters(400, 12, n_clusters=6, noise_std=0.3, seed=0).vectors


def test_relative_error_reference_points():
    vectors = np.random.default_rng(0).standard_normal((50, 4))
    assert relative_error(vectors, vectors) == 0.0
    assert relative_error(
        vectors, np.repeat(vectors.mean(axis=0, keepdims=True), 50, axis=0)
    ) == pytest.approx(1)


def test_gaussian_bound():
    assert gaussian_distortion_bound(0, 10) == 1.0
    assert gaussian_distortion_bound(10, 10) == pytest.approx(0.25)


def test_datasets_shapes_and_split():
    clusters = make_synthetic_clusters(100, 8, n_clusters=4, noise_std=0.1, seed=0)
    random = make_random_vectors(100, 8, seed=0)
    assert clusters.vectors.shape == random.vectors.shape == (100, 8)
    assert clusters.n_clusters == 4
    assert random.labels is None
    split = split_dataset(random, test_share=0.2, seed=0)
    assert (len(split.train), len(split.test)) == (80, 20)


def test_product_quantizer_blocks_do_not_overlap(small_vectors):
    quantizer = ProductQuantizer(n_codebooks=3, codebook_size=8, seed=0).fit(small_vectors)
    used = (quantizer.codebooks != 0).any(axis=1)
    assert (used.sum(axis=0) == 1).all()
    assert quantizer.n_bits == 9


def test_product_quantizer_encoding_is_optimal(small_vectors):
    quantizer = ProductQuantizer(n_codebooks=2, codebook_size=4, seed=0).fit(small_vectors)
    found = squared_errors(small_vectors[:20], quantizer.reconstruct(small_vectors[:20]))
    np.testing.assert_allclose(found, brute_force_codes(quantizer, small_vectors[:20]), rtol=1e-5)


def test_tree_dynamic_programming_is_exact(small_vectors):
    quantizer = TreeQuantizer(n_codebooks=4, codebook_size=4, seed=0, n_iterations=2).fit(small_vectors)
    found = squared_errors(small_vectors[:20], quantizer.reconstruct(small_vectors[:20]))
    np.testing.assert_allclose(found, brute_force_codes(quantizer, small_vectors[:20]), rtol=1e-5)


def test_tree_star_shape_is_exact(small_vectors):
    star = np.array([-1, 0, 0, 0])
    quantizer = TreeQuantizer(4, 4, seed=0, parents=star, n_iterations=2).fit(small_vectors)
    found = squared_errors(small_vectors[:20], quantizer.reconstruct(small_vectors[:20]))
    np.testing.assert_allclose(found, brute_force_codes(quantizer, small_vectors[:20]), rtol=1e-5)


def test_tree_codebooks_use_only_their_edges(small_vectors):
    quantizer = TreeQuantizer(n_codebooks=4, codebook_size=8, seed=0, n_iterations=2).fit(small_vectors)
    for vertex in range(4):
        incident = [edge for edge, ends in enumerate(quantizer.edges) if vertex in ends]
        outside = ~np.isin(quantizer.coordinate_edges, incident)
        assert not quantizer.codebooks[vertex][:, outside].any()


def test_tree_rejects_bad_parents():
    with pytest.raises(ValueError):
        TreeQuantizer(3, 4, seed=0, parents=np.array([-1, 2, 0]))


def test_wide_beam_search_is_exact(small_vectors):
    # With a beam as wide as a codebook, two codebooks are searched exhaustively.
    quantizer = AdditiveQuantizer(2, 4, seed=0, beam_width=4, n_iterations=2).fit(small_vectors)
    found = squared_errors(small_vectors[:20], quantizer.reconstruct(small_vectors[:20]))
    np.testing.assert_allclose(found, brute_force_codes(quantizer, small_vectors[:20]), rtol=1e-5)


@pytest.mark.parametrize("quantizer_class", [AdditiveQuantizer, TreeQuantizer])
def test_training_error_never_increases(small_vectors, quantizer_class):
    quantizer = quantizer_class(3, 8, seed=0, n_iterations=5, tolerance=0.0).fit(small_vectors)
    assert np.all(np.diff(quantizer.history) <= 1e-9)


def test_more_codebooks_reduce_error(small_vectors):
    for quantizer_class in (ProductQuantizer, AdditiveQuantizer, TreeQuantizer):
        errors = [
            relative_error(
                small_vectors, quantizer_class(m, 8, seed=0).fit(small_vectors).reconstruct(small_vectors)
            )
            for m in (2, 4)
        ]
        assert errors[1] < errors[0]


def test_unfitted_quantizer_raises():
    with pytest.raises(RuntimeError):
        ProductQuantizer(2, 4, seed=0).encode(np.zeros((3, 4)))

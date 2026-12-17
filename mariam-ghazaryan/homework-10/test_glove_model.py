"""Unit tests for the GloVe implementation and the dataset (run with: pytest)."""

import numpy as np
import pytest

from dataset import TEST_SENTENCE_GROUPS, manual_sentences, tokenize
from glove_model import (build_cooccurrence, build_vocab, load_glove, save_glove,
                         train_glove, train_numpy_glove)

OOV_WORDS = ["teachable", "unteacher", "supercomputer", "miscomputation", "unnaturally"]


def as_matrix(rows: np.ndarray, cols: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
    matrix = np.zeros((size, size))
    matrix[rows, cols] = values
    return matrix


@pytest.mark.unit
def test_vocab_is_sorted_by_frequency_and_respects_min_count():
    vocab = build_vocab([["b", "a", "b"], ["c", "b", "a"]], min_count=2)
    assert vocab == {"b": 0, "a": 1}


@pytest.mark.unit
def test_cooccurrence_is_symmetric_and_weighted_by_inverse_distance():
    vocab = {"a": 0, "b": 1, "c": 2}
    matrix = as_matrix(*build_cooccurrence([["a", "b", "c"]], vocab, window=2), 3)
    expected = np.array([[0, 1, 0.5], [1, 0, 1], [0.5, 1, 0]])
    np.testing.assert_allclose(matrix, expected)


@pytest.mark.unit
def test_cooccurrence_ignores_words_outside_the_window():
    vocab = {"a": 0, "b": 1, "c": 2}
    matrix = as_matrix(*build_cooccurrence([["a", "b", "c"]], vocab, window=1), 3)
    assert matrix[0, 2] == 0 and matrix[2, 0] == 0


@pytest.mark.unit
def test_training_reduces_loss_and_returns_one_vector_per_word():
    sentences = [["i", "love", "programming"], ["programming", "is", "fun"],
                 ["i", "love", "coding"]] * 20
    vocab = build_vocab(sentences)
    rows, cols, values = build_cooccurrence(sentences, vocab, window=2)
    vectors, losses = train_numpy_glove(rows, cols, values, len(vocab),
                                        vector_size=10, epochs=30)
    assert vectors.shape == (len(vocab), 10)
    assert losses[-1] < losses[0]


@pytest.mark.unit
def test_tokenize_lowercases_and_drops_non_alphabetic_tokens():
    assert tokenize("The Teacher , 42 teaches") == ["the", "teacher", "teaches"]


@pytest.mark.unit
def test_test_sentences_have_six_groups_and_no_oov_words():
    words = {w for sent in manual_sentences() for w in sent}
    assert len(TEST_SENTENCE_GROUPS) == 6
    assert not words & set(OOV_WORDS)
    assert {"unteachable", "recomputation", "unnaturalness"} <= words


@pytest.mark.unit
def test_train_glove_returns_keyed_vectors_that_survive_save_and_load(tmp_path):
    sentences = [["the", "teacher", "teaches"], ["the", "computer", "computes"]] * 10
    kv, backend = train_glove(sentences, vector_size=8, window=2, epochs=5)
    assert set(kv.index_to_key) == {"the", "teacher", "teaches", "computer", "computes"}
    assert "teachable" not in kv
    assert backend

    path = tmp_path / "glove.txt"
    save_glove(kv, path)
    loaded = load_glove(path)
    np.testing.assert_allclose(loaded["teacher"], kv["teacher"], rtol=1e-5)

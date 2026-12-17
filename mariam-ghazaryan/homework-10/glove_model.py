"""GloVe (Pennington, Socher & Manning, 2014) trained on our own corpus.

The assignment names glove_python_binary. That package only ships wheels for
Linux/Windows and Python <= 3.8, so `train_glove` uses it when it is installed
and otherwise falls back to this NumPy implementation of the same algorithm:

  1. co-occurrence matrix X with a symmetric window, each pair weighted 1/distance
  2. weighted least squares  J = sum f(X_ij) (w_i . w~_j + b_i + b~_j - log X_ij)^2
     with f(x) = min(1, (x / x_max) ** alpha)
  3. AdaGrad updates, one per co-occurrence pair (loop compiled with numba);
     the final vector of a word is w_i + w~_i
"""

import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
from numba import njit
from gensim.models import KeyedVectors

logger = logging.getLogger(__name__)

X_MAX = 100.0
ALPHA = 0.75


def build_vocab(sentences: list[list[str]], min_count: int = 1) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for sent in sentences:
        for word in sent:
            counts[word] += 1
    words = sorted((w for w, c in counts.items() if c >= min_count),
                   key=lambda w: (-counts[w], w))
    return {word: idx for idx, word in enumerate(words)}


def build_cooccurrence(sentences: list[list[str]], word_to_id: dict[str, int],
                       window: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (rows, cols, values) of the symmetric, 1/distance-weighted matrix."""
    vocab_size = len(word_to_id)
    counts: dict[int, float] = defaultdict(float)
    for sent in sentences:
        ids = [word_to_id[w] for w in sent if w in word_to_id]
        for pos, center in enumerate(ids):
            for dist in range(1, window + 1):
                if pos + dist >= len(ids):
                    break
                context = ids[pos + dist]
                weight = 1.0 / dist
                counts[center * vocab_size + context] += weight
                counts[context * vocab_size + center] += weight
    keys = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
    values = np.fromiter(counts.values(), dtype=np.float64, count=len(counts))
    return keys // vocab_size, keys % vocab_size, values


@njit(cache=True)
def _glove_epoch(order: np.ndarray, rows: np.ndarray, cols: np.ndarray,
                 log_x: np.ndarray, weight: np.ndarray, W: np.ndarray, C: np.ndarray,
                 b: np.ndarray, bc: np.ndarray, gW: np.ndarray, gC: np.ndarray,
                 gb: np.ndarray, gbc: np.ndarray, learning_rate: float) -> float:
    """One pass over all pairs, one AdaGrad update per pair (as in the original GloVe)."""
    total = 0.0
    dim = W.shape[1]
    for k in order:
        i, j = rows[k], cols[k]
        diff = b[i] + bc[j] - log_x[k]
        for d in range(dim):
            diff += W[i, d] * C[j, d]
        total += 0.5 * weight[k] * diff * diff
        g = weight[k] * diff
        for d in range(dim):
            grad_w = g * C[j, d]
            grad_c = g * W[i, d]
            W[i, d] -= learning_rate * grad_w / np.sqrt(gW[i, d])
            C[j, d] -= learning_rate * grad_c / np.sqrt(gC[j, d])
            gW[i, d] += grad_w * grad_w
            gC[j, d] += grad_c * grad_c
        b[i] -= learning_rate * g / np.sqrt(gb[i])
        bc[j] -= learning_rate * g / np.sqrt(gbc[j])
        gb[i] += g * g
        gbc[j] += g * g
    return total


def train_numpy_glove(rows: np.ndarray, cols: np.ndarray, values: np.ndarray,
                      vocab_size: int, vector_size: int = 100,
                      learning_rate: float = 0.05, epochs: int = 10,
                      seed: int = 42) -> tuple[np.ndarray, list[float]]:
    """Train GloVe with AdaGrad; returns (word vectors, mean loss per epoch)."""
    rng = np.random.default_rng(seed)
    scale = 0.5 / vector_size
    W = rng.uniform(-scale, scale, (vocab_size, vector_size))
    C = rng.uniform(-scale, scale, (vocab_size, vector_size))
    b = np.zeros(vocab_size)
    bc = np.zeros(vocab_size)
    gW, gC = np.ones_like(W), np.ones_like(C)
    gb, gbc = np.ones_like(b), np.ones_like(bc)

    log_x = np.log(values)
    weight = np.minimum(1.0, (values / X_MAX) ** ALPHA)
    losses: list[float] = []
    for epoch in range(epochs):
        order = rng.permutation(len(values))
        total = _glove_epoch(order, rows, cols, log_x, weight, W, C, b, bc,
                             gW, gC, gb, gbc, learning_rate)
        losses.append(total / len(values))
        logger.info("GloVe epoch %2d/%d  mean loss %.4f", epoch + 1, epochs, losses[-1])
    return W + C, losses


def _train_with_library(sentences: list[list[str]], vector_size: int, window: int,
                        learning_rate: float, epochs: int) -> tuple[list[str], np.ndarray]:
    from glove import Corpus, Glove  # glove_python_binary / glove_python

    corpus = Corpus()
    corpus.fit(sentences, window=window)
    model = Glove(no_components=vector_size, learning_rate=learning_rate)
    model.fit(corpus.matrix, epochs=epochs, no_threads=4, verbose=False)
    model.add_dictionary(corpus.dictionary)
    words = sorted(corpus.dictionary, key=corpus.dictionary.get)
    return words, model.word_vectors


def train_glove(sentences: list[list[str]], vector_size: int = 100, window: int = 5,
                learning_rate: float = 0.05, epochs: int = 10,
                min_count: int = 1) -> tuple[KeyedVectors, str]:
    """Train GloVe and return (KeyedVectors, name of the backend used)."""
    try:
        words, vectors = _train_with_library(sentences, vector_size, window,
                                             learning_rate, epochs)
        backend = "glove_python_binary"
    except ImportError:
        word_to_id = build_vocab(sentences, min_count)
        rows, cols, values = build_cooccurrence(sentences, word_to_id, window)
        logger.info("vocabulary %s words, %s non-zero co-occurrence pairs",
                    f"{len(word_to_id):,}", f"{len(values):,}")
        vectors, _ = train_numpy_glove(rows, cols, values, len(word_to_id),
                                       vector_size, learning_rate, epochs)
        words = list(word_to_id)
        backend = "NumPy implementation (glove_python_binary is not installable on macOS)"
    kv = KeyedVectors(vector_size=vector_size)
    kv.add_vectors(words, np.asarray(vectors, dtype=np.float32))
    return kv, backend


def save_glove(kv: KeyedVectors, path: Path) -> None:
    """Task 1.3: save the embeddings in the standard word2vec/GloVe text format."""
    kv.save_word2vec_format(str(path), binary=False)


def load_glove(path: Path) -> KeyedVectors:
    return KeyedVectors.load_word2vec_format(str(path), binary=False)

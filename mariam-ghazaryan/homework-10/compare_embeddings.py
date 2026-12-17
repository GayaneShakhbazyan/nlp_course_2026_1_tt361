"""GloVe vs Word2Vec vs FastText on the Brown corpus (Homework 10).

Part 1: trains the three models on the same data (Brown + Groups 1-6) with the
same parameters and saves them to models/.
Part 2: runs the four experiments and writes the tables to results.md.

Run:  python compare_embeddings.py
"""

import logging
import time
from pathlib import Path

from gensim.models import FastText, KeyedVectors, Word2Vec

from dataset import load_training_sentences
from glove_model import save_glove, train_glove

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent
MODEL_DIR = HERE / "models"
RESULTS_PATH = HERE / "results.md"

VECTOR_SIZE = 100
WINDOW = 5
LEARNING_RATE = 0.05
EPOCHS = 10
EXTRA_GLOVE_EPOCHS = 50
MIN_COUNT = 1
SEED = 42
TOP_N = 5

OOV_WORDS = ["teachable", "unteacher", "supercomputer", "miscomputation", "unnaturally"]
RARE_PAIRS = [("unteachable", "teacher"), ("recomputation", "computation"),
              ("unnaturalness", "natural")]
NEIGHBOUR_WORDS = ["teaching", "computation"]
ANALOGIES = [("teacher", "teaching", "computer"), ("natural", "naturally", "quick")]


def train_models(sentences: list[list[str]]) -> tuple[dict[str, KeyedVectors], str]:
    """Part 1: train and save Word2Vec, FastText and GloVe with the same parameters."""
    MODEL_DIR.mkdir(exist_ok=True)
    common = dict(vector_size=VECTOR_SIZE, window=WINDOW, min_count=MIN_COUNT,
                  epochs=EPOCHS, sg=1, seed=SEED, workers=1)

    logger.info("Training Word2Vec (skip-gram)...")
    w2v = Word2Vec(sentences, **common)
    w2v.save(str(MODEL_DIR / "word2vec.model"))

    logger.info("Training FastText (skip-gram, char n-grams 3-6)...")
    fasttext = FastText(sentences, min_n=3, max_n=6, **common)
    fasttext.save(str(MODEL_DIR / "fasttext.model"))

    logger.info("Training GloVe (%d epochs, as required)...", EPOCHS)
    glove, backend = train_glove(sentences, VECTOR_SIZE, WINDOW, LEARNING_RATE,
                                 EPOCHS, MIN_COUNT)
    save_glove(glove, MODEL_DIR / "glove_vectors.txt")

    # Extra run: on a corpus as small as Brown, 10 passes are not enough for GloVe.
    logger.info("Training GloVe (%d epochs, extra comparison)...", EXTRA_GLOVE_EPOCHS)
    glove_long, _ = train_glove(sentences, VECTOR_SIZE, WINDOW, LEARNING_RATE,
                                EXTRA_GLOVE_EPOCHS, MIN_COUNT)
    save_glove(glove_long, MODEL_DIR / f"glove_vectors_{EXTRA_GLOVE_EPOCHS}ep.txt")

    models = {"Word2Vec": w2v.wv, "FastText": fasttext.wv, "GloVe": glove,
              f"GloVe {EXTRA_GLOVE_EPOCHS} ep.": glove_long}
    return models, backend


def has_vector(kv: KeyedVectors, word: str) -> bool:
    """FastText builds vectors for unseen words from n-grams; the others cannot."""
    try:
        kv.get_vector(word)
        return True
    except KeyError:
        return False


def similarity(kv: KeyedVectors, a: str, b: str) -> str:
    if not (has_vector(kv, a) and has_vector(kv, b)):
        return "no vector"
    return f"{kv.similarity(a, b):.4f}"


def neighbours(kv: KeyedVectors, word: str) -> str:
    if not has_vector(kv, word):
        return "no vector"
    return ", ".join(f"{w} ({s:.2f})" for w, s in kv.most_similar(word, topn=TOP_N))


def analogy(kv: KeyedVectors, a: str, b: str, c: str) -> str:
    """a : b = c : ?   ->   vector(b) - vector(a) + vector(c)"""
    if not all(has_vector(kv, w) for w in (a, b, c)):
        return "no vector"
    top = kv.most_similar(positive=[b, c], negative=[a], topn=3)
    return ", ".join(f"{w} ({s:.2f})" for w, s in top)


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def run_experiments(models: dict[str, KeyedVectors]) -> list[str]:
    names = list(models)
    sections = ["## Experiment 1: OOV words", table(
        ["Word"] + [f"{n} vector?" for n in names],
        [[w] + ["yes" if has_vector(models[n], w) else "no" for n in names]
         for w in OOV_WORDS])]

    sections += ["## Experiment 2: Rare words (cosine similarity)", table(
        ["Pair"] + names,
        [[f"({a}, {b})"] + [similarity(models[n], a, b) for n in names]
         for a, b in RARE_PAIRS])]

    sections.append("## Experiment 3: Top 5 most similar words")
    for word in NEIGHBOUR_WORDS:
        sections += [f"**{word}**", table(["Model", "Top 5"],
                                          [[n, neighbours(models[n], word)] for n in names])]

    sections.append("## Experiment 4: Analogies (top 3 answers)")
    for a, b, c in ANALOGIES:
        sections += [f"**{a} : {b} = {c} : ?**", table(
            ["Model", "Answer"], [[n, analogy(models[n], a, b, c)] for n in names])]
    return sections


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sentences = load_training_sentences()
    tokens = sum(len(s) for s in sentences)
    logger.info("Training data: %s sentences, %s tokens", f"{len(sentences):,}", f"{tokens:,}")

    start = time.perf_counter()
    models, backend = train_models(sentences)
    logger.info("Training finished in %.0f s", time.perf_counter() - start)

    vocab = {name: f"{len(kv.index_to_key):,}" for name, kv in models.items()}
    header = [
        "# Results: GloVe vs Word2Vec vs FastText",
        f"Data: {len(sentences):,} sentences, {tokens:,} tokens (Brown + Groups 1-6).",
        f"Parameters: vector_size={VECTOR_SIZE}, window={WINDOW}, epochs={EPOCHS}, "
        f"min_count={MIN_COUNT}, GloVe learning_rate={LEARNING_RATE}, seed={SEED}.",
        f"Vocabulary: {', '.join(f'{n} {v}' for n, v in vocab.items())}.",
        f"GloVe backend: {backend}.",
    ]
    report = "\n\n".join(header + run_experiments(models)) + "\n"
    RESULTS_PATH.write_text(report)
    print(report)


if __name__ == "__main__":
    main()

"""Armenian Word2Vec on the ILUR news corpus (Homework 9).

1. Preprocess all training articles (7 categories), drop words seen < 5 times.
2. Train a skip-gram Word2Vec with negative sampling (gensim):
   vector_size=300, window=5, negative=15, epochs=20.
3. Save the model and evaluate it: Armenian word analogies, nearest neighbours.

Put the unpacked corpus next to this script:
    data/ilur-news-corpus/train/<category>/*.txt
    data/word_analogy_task_hy.txt
Run:  python train_word2vec.py
"""

import logging
import time
from collections import Counter
from pathlib import Path

from gensim.models import KeyedVectors, Word2Vec

from preprocessing import MIN_WORD_FREQ, load_corpus, remove_rare_words

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
TRAIN_DIR = DATA_DIR / "ilur-news-corpus" / "train"
ANALOGY_FILE = DATA_DIR / "word_analogy_task_hy.txt"
MODEL_PATH = HERE / "models" / "word2vec_armenian.model"
RESULTS_PATH = HERE / "results.md"

PARAMS = dict(vector_size=300, window=5, negative=15, epochs=20,
              sg=1, hs=0, min_count=MIN_WORD_FREQ, workers=4, seed=42)

NEIGHBOUR_WORDS = ["հայաստան", "երևան", "ֆուտբոլ", "կառավարություն",
                   "տնտեսություն", "անձրև", "թատրոն", "վթար"]
EXAMPLE_ANALOGIES = [("երևան", "հայաստան", "թբիլիսի"),    # capital -> country
                     ("տղամարդ", "կին", "թագավոր"),       # man : woman = king : ?
                     ("լավ", "ավելի", "վատ")]


def train(sentences: list[list[str]]) -> Word2Vec:
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model = Word2Vec(sentences, **PARAMS)
    model.save(str(MODEL_PATH))
    return model


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def analogy_section(kv: KeyedVectors) -> list[str]:
    score, sections = kv.evaluate_word_analogies(str(ANALOGY_FILE), case_insensitive=True,
                                                 restrict_vocab=len(kv))
    rows = []
    for section in sections:
        done = len(section["correct"]) + len(section["incorrect"])
        accuracy = f"{len(section['correct']) / done:.1%}" if done else "-"
        rows.append([section["section"], str(len(section["correct"])), str(done), accuracy])
    return ["## Analogy test (word_analogy_task_hy.txt)",
            f"Overall accuracy on the questions whose 4 words are all in the vocabulary: "
            f"**{score:.1%}**.", table(["Section", "Correct", "Answered", "Accuracy"], rows)]


def neighbours_section(kv: KeyedVectors) -> list[str]:
    rows = []
    for word in NEIGHBOUR_WORDS:
        top = (", ".join(f"{w} ({s:.2f})" for w, s in kv.most_similar(word, topn=5))
               if word in kv else "not in vocabulary")
        rows.append([word, top])
    return ["## Top 5 most similar words", table(["Word", "Neighbours"], rows)]


def examples_section(kv: KeyedVectors) -> list[str]:
    rows = []
    for a, b, c in EXAMPLE_ANALOGIES:
        if all(w in kv for w in (a, b, c)):
            top = kv.most_similar(positive=[b, c], negative=[a], topn=3)
            answer = ", ".join(f"{w} ({s:.2f})" for w, s in top)
        else:
            answer = "word not in vocabulary"
        rows.append([f"{a} : {b} = {c} : ?", answer])
    return ["## Example analogies", table(["Question", "Top 3 answers"], rows)]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not TRAIN_DIR.is_dir():
        raise SystemExit(f"Corpus not found: {TRAIN_DIR}. Unpack ilur-news-corpus.7z into data/.")

    raw = load_corpus(TRAIN_DIR)
    sentences = remove_rare_words(raw)
    raw_tokens = sum(len(s) for s in raw)
    tokens = sum(len(s) for s in sentences)
    vocab = Counter(w for s in sentences for w in s)
    logger.info("%s sentences, %s tokens (%s before removing rare words), vocabulary %s",
                f"{len(sentences):,}", f"{tokens:,}", f"{raw_tokens:,}", f"{len(vocab):,}")

    start = time.perf_counter()
    model = train(sentences)
    minutes = (time.perf_counter() - start) / 60
    logger.info("Training finished in %.1f min, saved to %s", minutes, MODEL_PATH)

    kv = model.wv
    header = [
        "# Results: Armenian Word2Vec (ILUR news corpus)",
        f"Training data: {len(list(TRAIN_DIR.rglob('*.txt'))):,} articles from 7 categories, "
        f"{len(sentences):,} sentences, {tokens:,} tokens after preprocessing "
        f"({raw_tokens:,} before removing words seen < {MIN_WORD_FREQ} times).",
        f"Vocabulary: {len(kv):,} words. Training time: {minutes:.1f} min.",
        "Parameters: skip-gram, negative sampling, " +
        ", ".join(f"{k}={v}" for k, v in PARAMS.items() if k not in ("sg", "hs")) + ".",
        "Most frequent words: " + ", ".join(w for w, _ in vocab.most_common(15)) + ".",
    ]
    report = "\n\n".join(header + neighbours_section(kv) + examples_section(kv)
                         + analogy_section(kv)) + "\n"
    RESULTS_PATH.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

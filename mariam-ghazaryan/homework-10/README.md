# Homework 10: GloVe vs Word2Vec vs FastText (Brown corpus)

GloVe embeddings are trained on the Brown corpus and compared with Word2Vec and FastText trained on exactly the same data with the same parameters.

## Files

| File | What it does |
|---|---|
| `dataset.py` | Task 1.1: all Brown sentences + the hand-written test sentences (Groups 1–6) |
| `glove_model.py` | Task 1.2–1.3: GloVe training (co-occurrence matrix + AdaGrad) and saving |
| `compare_embeddings.py` | trains the three models and runs the four experiments |
| `results.md` | full output tables (written by the script) |
| `test_glove_model.py` | unit tests (`pytest`) |

Run (Python 3.10):

```bash
pip install -r requirements.txt
python compare_embeddings.py
pytest
```

The models are saved to `models/` (not committed because of their size): `glove_vectors.txt` (GloVe in the standard text format), `word2vec.model`, `fasttext.model`.

## Part 1: Training

- **Data:** 56,780 sentences, 981,822 tokens. The Groups 1–6 sentences add the teach/compute/natural families and the rare words `unteachable`, `recomputation`, `unnaturalness` (2 times each). The OOV test words are deliberately not used.
- **Parameters (all models):** vector_size = 100, window = 5, epochs = 10, min_count = 1. GloVe: learning_rate = 0.05, x_max = 100, α = 0.75. Word2Vec and FastText: skip-gram, seed 42.
- **Library:** `glove_python_binary` only has wheels for Linux/Windows and Python ≤ 3.8, so it cannot be installed on macOS. `glove_model.py` uses it automatically when it is installed. Otherwise it falls back to its own implementation of the same algorithm:
  1. a co-occurrence matrix with each pair weighted by 1/distance,
  2. the weighted least-squares loss,
  3. one AdaGrad update per pair, with the loop compiled with numba.
- **Saving (Task 1.3):** `models/glove_vectors.txt`, loadable with `gensim.models.KeyedVectors.load_word2vec_format`.

## Part 2: Results

The full tables are in [results.md](results.md). The extra column **"GloVe 50 ep."** is the same GloVe model trained for 50 epochs instead of 10.

### Experiment 1: OOV words

| Word | Word2Vec | FastText | GloVe |
|---|---|---|---|
| teachable, unteacher, supercomputer, miscomputation | no vector | **vector** | no vector |
| unnaturally | vector | vector | vector |

Only FastText can build vectors for unseen words, because it sums the vectors of their character n-grams. `unnaturally` occurs once in the Brown corpus, so with min_count = 1 it is not really OOV for any model.

### Experiment 2: Rare words (cosine similarity)

| Pair | Word2Vec | FastText | GloVe | GloVe 50 ep. |
|---|---|---|---|---|
| (unteachable, teacher) | 0.68 | 0.68 | −0.94 | −0.53 |
| (recomputation, computation) | 0.88 | **0.97** | 0.94 | 0.72 |
| (unnaturalness, natural) | 0.64 | **0.82** | −0.91 | −0.18 |

FastText gives the highest similarities, because the rare word shares most of its n-grams with the common word. Word2Vec only sees two contexts for each rare word. GloVe fails on rare words: a word with 2 occurrences has only a few small co-occurrence counts, and they get very little weight in the loss (f(x) = (x/100)^0.75).

### Experiment 3: Top 5 most similar words

| Model | teaching | computation |
|---|---|---|
| Word2Vec | counseling, qualifications, comprehensive, selecting, improving | paralanguage, dsw, restorability, deriving, improbable |
| FastText | aching, preaching, bleaching, beaching, reaching | **recomputation**, compilation, compensation, consummation, complication |
| GloVe | musical, health, management, scientific, ends (all 0.99) | eleanor, callous, dingy, del, postal (all 0.99) |

- Word2Vec gives topical neighbours: school and education words for *teaching*.
- FastText gives words that look alike, sharing the suffixes *-aching* and *-tion*. This is morphology, but not always meaning.
- GloVe with 10 epochs is not trained enough on a 1M-word corpus. All vectors still point in almost the same direction (cosine 0.99 for unrelated words). After 50 epochs the vectors separate (e.g. `man` → woman, girl, boy, young, child), but 1M words are still too little data for good GloVe neighbours.

### Experiment 4: Morphological analogies

| Question | Word2Vec | FastText | GloVe |
|---|---|---|---|
| teacher : teaching = computer : ? | equilibrium | **computing** | juvenile |
| natural : naturally = quick : ? | helpless | **quickly** | planned |

FastText solves both analogies, because the *-ing* and *-ly* n-grams carry the morphological relation. Word2Vec and GloVe treat words as atomic units and fail.

## Conclusion

| | Word2Vec | FastText | GloVe |
|---|---|---|---|
| OOV words | ✗ | ✓ | ✗ |
| Rare words | medium | best | poor |
| Morphology / analogies | ✗ | ✓ | ✗ |
| Needs | local context | local context + subwords | global counts, a large corpus or many epochs |

On a small corpus like Brown, FastText is the best of the three for OOV words, rare words and morphology. GloVe needs more data or more training passes than the required 10 epochs.

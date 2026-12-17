# Results: GloVe vs Word2Vec vs FastText

Data: 56,780 sentences, 981,822 tokens (Brown + Groups 1-6).

Parameters: vector_size=100, window=5, epochs=10, min_count=1, GloVe learning_rate=0.05, seed=42.

Vocabulary: Word2Vec 40,236, FastText 40,236, GloVe 40,236, GloVe 50 ep. 40,236.

GloVe backend: NumPy implementation (glove_python_binary is not installable on macOS).

## Experiment 1: OOV words

| Word | Word2Vec vector? | FastText vector? | GloVe vector? | GloVe 50 ep. vector? |
|---|---|---|---|---|
| teachable | no | yes | no | no |
| unteacher | no | yes | no | no |
| supercomputer | no | yes | no | no |
| miscomputation | no | yes | no | no |
| unnaturally | yes | yes | yes | yes |

## Experiment 2: Rare words (cosine similarity)

| Pair | Word2Vec | FastText | GloVe | GloVe 50 ep. |
|---|---|---|---|---|
| (unteachable, teacher) | 0.6805 | 0.6825 | -0.9369 | -0.5260 |
| (recomputation, computation) | 0.8832 | 0.9718 | 0.9432 | 0.7157 |
| (unnaturalness, natural) | 0.6430 | 0.8217 | -0.9056 | -0.1768 |

## Experiment 3: Top 5 most similar words

**teaching**

| Model | Top 5 |
|---|---|
| Word2Vec | counseling (0.85), qualifications (0.84), comprehensive (0.84), selecting (0.83), improving (0.83) |
| FastText | aching (0.93), preaching (0.92), bleaching (0.90), beaching (0.89), reaching (0.89) |
| GloVe | musical (0.99), health (0.99), management (0.99), scientific (0.99), ends (0.99) |
| GloVe 50 ep. | handling (0.84), christian (0.83), standards (0.82), personnel (0.81), continuing (0.80) |

**computation**

| Model | Top 5 |
|---|---|
| Word2Vec | paralanguage (0.93), dsw (0.92), restorability (0.92), deriving (0.92), improbable (0.91) |
| FastText | recomputation (0.97), compilation (0.97), compensation (0.95), consummation (0.94), complication (0.94) |
| GloVe | eleanor (0.99), callous (0.99), dingy (0.99), del (0.99), postal (0.99) |
| GloVe 50 ep. | ionosphere (0.90), waco (0.90), illustrating (0.90), parenchyma (0.90), conditional (0.90) |

## Experiment 4: Analogies (top 3 answers)

**teacher : teaching = computer : ?**

| Model | Answer |
|---|---|
| Word2Vec | equilibrium (0.82), ultraviolet (0.81), lookup (0.81) |
| FastText | computing (0.89), compiling (0.83), composing (0.83) |
| GloVe | juvenile (0.98), missionary (0.98), rental (0.98) |
| GloVe 50 ep. | drexel (0.89), disarmed (0.88), bogus (0.88) |

**natural : naturally = quick : ?**

| Model | Answer |
|---|---|
| Word2Vec | helpless (0.69), cathy (0.68), wasted (0.67) |
| FastText | quickly (0.88), quickie (0.83), quietly (0.83) |
| GloVe | planned (0.99), helped (0.98), suddenly (0.98) |
| GloVe 50 ep. | trot (0.77), occasionally (0.76), wear (0.75) |

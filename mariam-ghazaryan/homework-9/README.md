# Homework 9: Armenian Word2Vec (ILUR news corpus)

A skip-gram Word2Vec model with negative sampling, trained on Armenian news articles.

## Files

| File | What it does |
|---|---|
| `preprocessing.py` | Task 3.1: cleaning and tokenizing Armenian text |
| `train_word2vec.py` | Task 3.2–3.4: training, saving and evaluating the model |
| `results.md` | full results (written by the script) |
| `test_preprocessing.py` | unit tests (`pytest`), 100% coverage of `preprocessing.py` |

Run (Python 3.10). Unpack `ilur-news-corpus.7z` into `data/` first:

```
data/ilur-news-corpus/train/<category>/text-*.txt
data/word_analogy_task_hy.txt
```

```bash
pip install -r requirements.txt
python train_word2vec.py
pytest
```

The corpus (`data/`) and the trained model (`models/word2vec_armenian.model`, ~50 MB) are not committed because of their size.

## 3.1 Preprocessing

1. Read every article of the 7 training categories (accidents, culture, economy, politics, society, sport, weather) as UTF-8.
2. **Normalize Armenian characters:** Unicode NFC, and remove the marks written inside words (՞ ՜ ՛ ՟). The classical spelling «եւ» is unified with «և», so «Երեւան» and «Երևան» become the same word.
3. **Dates and times:** `12.05.2014`, `10:30`, `2:1` are removed before splitting into sentences, because many Armenian texts use «:» as the full stop.
4. **Numbers** are removed together with the case ending written after them (`15-ին`, `3-րդ`), so that no word fragments are left.
5. **Sentences** are split on «։», «:», «.», «!», «?», «…» and line breaks.
6. **Punctuation:** only Armenian words are kept, which drops «», commas, brackets and Latin words. Hyphenated words such as «ՀՀ-ն» are kept.
7. **Lowercasing** and **tokenization**.
8. **Rare words** (frequency < 5) are removed.

Result: 9,943 articles → 98,540 sentences, 1,231,609 tokens (1,343,564 before removing rare words), vocabulary 21,975 words.

## 3.2–3.4 Model

gensim `Word2Vec` with skip-gram (`sg=1`) and negative sampling (`hs=0`):

| Parameter | Value |
|---|---|
| vector_size | 300 |
| window | 5 |
| negative | 15 |
| epochs | 20 |
| min_count | 5 |

Training takes about 2 minutes on 4 threads.

## Results

The full tables are in [results.md](results.md).

**Nearest neighbours.** The model learned clear topical groups:

| Word | Top neighbours |
|---|---|
| անձրև (rain) | ամպրոպ (thunderstorm), կարճատև (short), տեղումներ (precipitation), կարկուտ (hail) |
| ֆուտբոլ (football) | Մեսսի, բասկետբոլ (basketball), աթլետիկա (athletics), Ռոնալդու |
| երևան (Yerevan) | քաղաքի (city), Թբիլիսի, Էջմիածին |
| հայաստան (Armenia) | Վրաստան (Georgia), հանրապետություն (republic), Լյուքսեմբուրգ |
| վթար (accident) | խողովակների (pipes), բռնկումով (by a fire), փլուզում (collapse) |

**Analogy test** (`word_analogy_task_hy.txt`): 1.1% accuracy (17 / 1,518). The accuracy is low, for two reasons:
- **90% of the questions cannot be asked.** Their words are not in the vocabulary, because 1.2 million tokens of news cover few capitals, currencies and grammatical forms.
- **Too little data for analogies.** Analogy arithmetic usually needs hundreds of millions of tokens. With this little data the model learns topical similarity (above) much better than exact linear relations. The best section is *family* (8%).

More data would improve the analogies most, for example adding the test split or a larger Armenian corpus. A FastText model would also help, because Armenian has many word forms per word.

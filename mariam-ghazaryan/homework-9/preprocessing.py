"""Armenian text preprocessing for Word2Vec (Task 3.1).

Steps: Unicode normalization -> remove dates/times and numbers -> split into
sentences -> handle punctuation -> lowercase -> tokenize -> drop rare words.
"""

import re
import unicodedata
from collections import Counter
from pathlib import Path

MIN_WORD_FREQ = 5

# Armenian letters: capitals U+0531-U+0556, small U+0561-U+0587 (incl. the ligature և).
ARMENIAN_LETTERS = "\u0531-\u0556\u0561-\u0587"
# A word starts only at a word boundary: never in the middle of another word and
# never right after a hyphen glued to a Latin word or number (the suffix in "FIFA-ի").
ARMENIAN_WORD = re.compile(
    rf"(?<![A-Za-z0-9{ARMENIAN_LETTERS}-])[{ARMENIAN_LETTERS}]+(?:-[{ARMENIAN_LETTERS}]+)*")

# Dates (12.05.2014, 12/05/14, 2014-05-12), times (10:30, 10:30:15) and scores
# (2:1). They are removed before sentence splitting, because ":" ends sentences.
DATE_OR_TIME = re.compile(
    r"\b\d{1,4}[./-]\d{1,2}[./-]\d{1,4}\b|\b\d+:\d+(?::\d+)?\b")
# Numbers together with a case ending written after a hyphen: 15-ին, 2014-ը, 3-րդ.
NUMBER = re.compile(rf"\d+(?:[.,]\d+)*(?:-[{ARMENIAN_LETTERS}]+)?")

# Sentence ends: Armenian full stop "։", the ASCII colon that many Armenian texts
# use instead of it, the Latin full stop, "!", "?", "…" and line breaks.
SENTENCE_END = re.compile(r"[։:.!?…\n]+")

# Characters that are normalized before tokenizing.
CHAR_MAP = str.maketrans({
    "\u055e": "",   # question mark (written inside the word)
    "\u055c": "",   # exclamation mark (written inside the word)
    "\u055b": "",   # emphasis mark (written inside the word)
    "\u055f": "",   # abbreviation mark
    "\u2024": " ",  # one-dot leader, used as an Armenian full stop
    "\u00ad": "",   # soft hyphen
})


def normalize(text: str) -> str:
    """Unicode NFC and removal of the marks Armenian writes inside a word."""
    return unicodedata.normalize("NFC", text).translate(CHAR_MAP)


def remove_numbers_and_dates(text: str) -> str:
    return NUMBER.sub(" ", DATE_OR_TIME.sub(" ", text))


def tokenize(sentence: str) -> list[str]:
    """Armenian words only, lowercased; Latin words and punctuation are dropped.

    The letter 'և' is written 'եւ' in classical spelling (Երեւան / Երևան), so the
    two forms are unified. 'ե' + 'ւ' never occurs otherwise ('ու' is 'ո' + 'ւ').
    """
    return [word.lower().replace("եւ", "և") for word in ARMENIAN_WORD.findall(sentence)]


def preprocess_text(text: str) -> list[list[str]]:
    """One document -> list of tokenized sentences (empty sentences removed)."""
    clean = remove_numbers_and_dates(normalize(text))
    sentences = (tokenize(part) for part in SENTENCE_END.split(clean))
    return [sent for sent in sentences if sent]


def remove_rare_words(sentences: list[list[str]],
                      min_freq: int = MIN_WORD_FREQ) -> list[list[str]]:
    counts = Counter(word for sent in sentences for word in sent)
    filtered = ([w for w in sent if counts[w] >= min_freq] for sent in sentences)
    return [sent for sent in filtered if len(sent) > 1]


def load_corpus(root: Path) -> list[list[str]]:
    """Read every .txt file under root (all categories) as UTF-8."""
    sentences: list[list[str]] = []
    for path in sorted(root.rglob("*.txt")):
        sentences.extend(preprocess_text(path.read_text(encoding="utf-8", errors="replace")))
    return sentences

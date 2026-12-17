"""Training data shared by Word2Vec, FastText and GloVe (Task 1.1).

All Brown corpus sentences plus the manually added test sentences (Groups 1-6).
Every model is trained on exactly this list, so the comparison is fair.
"""

import nltk

# Groups 1-6: sentences added by hand so that the morphological families and the
# rare words of the experiments appear in the training data.
# The OOV test words (teachable, unteacher, supercomputer, miscomputation,
# unnaturally) are deliberately NOT used here.
TEST_SENTENCE_GROUPS: dict[str, list[str]] = {
    "Group 1: teach family": [
        "the teacher is teaching the students how to teach",
        "she teaches math and he teaches history",
        "good teaching makes every teacher proud",
    ],
    "Group 2: compute family": [
        "the computer can compute the result in a second",
        "the computation was computed by a computer",
        "computational methods make every computation faster",
    ],
    "Group 3: natural family": [
        "the natural beauty of the valley surprised everyone",
        "it is natural to speak naturally with friends",
    ],
    "Group 4: rare word unteachable": [
        "this difficult lesson seemed unteachable to the teacher",
        "an unteachable student challenges every teacher",
    ],
    "Group 5: rare word recomputation": [
        "the recomputation of the computation took hours",
        "a careful recomputation gave the same computation result",
    ],
    "Group 6: rare word unnaturalness": [
        "the unnaturalness of the scene did not feel natural",
        "critics noticed the unnaturalness of the natural setting",
    ],
}


def tokenize(text: str) -> list[str]:
    """Lowercase and keep alphabetic tokens only (same rule for all models)."""
    return [word.lower() for word in text.split() if word.isalpha()]


def load_brown_sentences() -> list[list[str]]:
    try:
        nltk.data.find("corpora/brown")
    except LookupError:
        nltk.download("brown", quiet=True)
    from nltk.corpus import brown

    sentences = ([w.lower() for w in sent if w.isalpha()] for sent in brown.sents())
    return [sent for sent in sentences if sent]


def manual_sentences() -> list[list[str]]:
    return [tokenize(s) for group in TEST_SENTENCE_GROUPS.values() for s in group]


def load_training_sentences() -> list[list[str]]:
    return load_brown_sentences() + manual_sentences()

"""Unit tests for the Armenian preprocessing (run with: pytest)."""

import pytest

from preprocessing import (load_corpus, normalize, preprocess_text, remove_numbers_and_dates,
                           remove_rare_words, tokenize)


@pytest.mark.unit
def test_normalize_removes_marks_written_inside_words():
    assert normalize("Ինչու՞ գնաց, ո՜վ") == "Ինչու գնաց, ով"


@pytest.mark.unit
def test_classical_and_reformed_spelling_of_ev_give_the_same_token():
    assert tokenize("Երեւան Երևան եւ և թեւ") == ["երևան", "երևան", "և", "և", "թև"]


@pytest.mark.unit
def test_dates_times_and_numbers_are_removed():
    text = remove_numbers_and_dates("12.05.2014 ժամը 10:30 եղավ 1,5 մլն")
    assert not any(ch.isdigit() for ch in text)


@pytest.mark.unit
def test_tokenize_lowercases_and_keeps_only_armenian_words():
    assert tokenize("«Արարատը» FIFA-ի հետ, ՀՖՖ-ն") == ["արարատը", "հետ", "հֆֆ-ն"]


@pytest.mark.unit
def test_text_is_split_into_sentences_on_armenian_and_ascii_full_stops():
    text = "Արարատը հաղթեց 2:1 հաշվով: Մարզիչը գոհ է։ Խաղը ավարտվեց."
    assert preprocess_text(text) == [["արարատը", "հաղթեց", "հաշվով"],
                                     ["մարզիչը", "գոհ", "է"], ["խաղը", "ավարտվեց"]]


@pytest.mark.unit
def test_rare_words_and_one_word_sentences_are_removed():
    sentences = [["ա", "բ"]] * 5 + [["ա", "գ"]]
    result = remove_rare_words(sentences, min_freq=5)
    assert result == [["ա", "բ"]] * 5


@pytest.mark.unit
def test_load_corpus_reads_every_category(tmp_path):
    for category, text in [("sport", "Խաղը սկսվեց:"), ("weather", "Անձրև կլինի։")]:
        (tmp_path / category).mkdir()
        (tmp_path / category / "text-1.txt").write_text(text, encoding="utf-8")
    assert load_corpus(tmp_path) == [["խաղը", "սկսվեց"], ["անձրև", "կլինի"]]


@pytest.mark.unit
def test_numbers_with_case_endings_leave_no_fragments():
    assert preprocess_text("Դեկտեմբերի 15-ին և 3-րդ օրը, ՀՀ-ն") == [
        ["դեկտեմբերի", "և", "օրը", "հհ-ն"]]

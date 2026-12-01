from derma.chunking import split_passages


def test_packs_sentences_up_to_limit():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    parts = split_passages(text, 600)
    assert len(parts) > 1
    assert all(len(p) <= 600 for p in parts) and " ".join(parts) == text
    assert all(p.endswith(".") for p in parts)
    assert all(len(p) > 500 for p in parts[:-1])          # packed, not one sentence each


def test_arabic_question_mark_is_a_boundary():
    assert split_passages("ما هو الجرب؟ هو مرض جلدي.", 15, min_chars=0) == ["ما هو الجرب؟", "هو مرض جلدي."]


def test_long_sentence_is_cut_at_a_space():
    parts = split_passages("word " * 400, 600)
    assert all(len(p) <= 600 for p in parts) and all(set(p.split()) == {"word"} for p in parts)
    assert sum(len(p.split()) for p in parts) == 400


def test_long_run_without_spaces_is_still_cut():
    parts = split_passages("x" * 1500, 600)
    assert [len(p) for p in parts] == [600, 600, 300]


def test_empty_and_short():
    assert split_passages("") == [] and split_passages("One.") == ["One."]


FULL = " ".join(f"Sentence number {i} is here." for i in range(21))        # one passage's worth: 577 characters
HEADING = "What causes this condition in adults?"
LONG = ("word " * 117).strip() + "."                                       # 585 characters, one sentence


def test_short_tail_joins_the_previous_passage():
    text = FULL + " Porphyria cutanea tarda."
    assert len(FULL) <= 600 < len(text)
    assert split_passages(text, 600) == [text]                              # not a 24-character passage of its own


def test_short_heading_before_a_long_sentence_joins_what_follows():
    parts = split_passages(f"{FULL} {HEADING} {LONG}", 600)
    assert parts == [FULL, f"{HEADING} {LONG}"]


def test_no_passage_under_the_minimum_and_nothing_lost():
    text = " ".join([FULL, HEADING, LONG, "y" * 30 + "."])
    parts = split_passages(text, 600, min_chars=100)
    assert " ".join(parts) == text and all(100 <= len(p) <= 700 for p in parts)
    assert [len(p) for p in split_passages(text, 600, min_chars=0)] == [577, 37, 585, 31]     # what it prevents


def test_minimum_can_be_switched_off():
    assert split_passages(FULL + " Porphyria cutanea tarda.", 600, min_chars=0) == [FULL, "Porphyria cutanea tarda."]

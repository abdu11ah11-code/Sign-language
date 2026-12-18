"""ASL and PSL lexicon helpers."""

from __future__ import annotations

from sign_bridge.language import asl_lexicon, psl_lexicon


def test_urdu_for_accepts_lexicon_and_label_forms() -> None:
    assert psl_lexicon.urdu_for("THANK YOU") == "shukriya"
    assert psl_lexicon.urdu_for("THANK_YOU") == "shukriya"
    assert psl_lexicon.urdu_for(" water ") == "paani"


def test_urdu_for_unknown_gloss_is_none() -> None:
    assert psl_lexicon.urdu_for("NOT_A_SIGN") is None


def test_every_psl_label_has_an_urdu_word() -> None:
    words = [label for label in psl_lexicon.all_labels() if len(label) > 1]
    assert words
    assert all(psl_lexicon.urdu_for(label) for label in words)


def test_display_name_adds_urdu_letter_for_alphabet_signs() -> None:
    assert psl_lexicon.display_name("KAF") == "Kaf · ق"
    assert psl_lexicon.display_name("1_HAY") == "1 Hay · ح"


def test_display_name_for_words_and_asl_compounds() -> None:
    assert psl_lexicon.display_name("THANK_YOU") == "Thank You"
    assert psl_lexicon.display_name("ICECREAM") == "Ice Cream"
    assert psl_lexicon.display_name("TV") == "TV"


def test_asl_readable_expands_compounds_and_keeps_acronyms() -> None:
    assert asl_lexicon.readable("glasswindow") == "glass window"
    assert asl_lexicon.readable("TV") == "TV"
    assert asl_lexicon.readable("HELLO") is None


def test_asl_lookup_url_uses_first_reading_and_encodes_spaces() -> None:
    url = asl_lexicon.lookup_url("HESHEIT")
    assert url.endswith("search_query=ASL+sign+he")
    assert asl_lexicon.lookup_url("THANK_YOU").endswith("ASL+sign+thank+you")


def test_asl_labels_use_underscores_and_start_with_alphabet() -> None:
    labels = asl_lexicon.all_labels()
    assert labels[: len(asl_lexicon.ASL_ALPHABET)] == list(asl_lexicon.ASL_ALPHABET)
    assert not any(" " in label for label in labels)
    assert len(labels) == len(set(labels))

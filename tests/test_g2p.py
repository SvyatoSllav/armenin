"""G2P: фонемы и спаны букв на золотом наборе орфографии (I4).

Фонемы приходят от eSpeak, спаны — от таблицы правил пакета. Проверяется
именно сшивка: диграфы, начальные ե/ո, лигатура և, вставной ə и буквы,
для которых приоритет отдан правилам (ռ/ր).
"""

from __future__ import annotations

import pytest

# (слово, ожидаемые фонемы, ожидаемые спаны букв)
GOLDEN = [
    ("ես", "j e s", [(0, 1), (0, 1), (1, 2)]),
    ("դու", "d u", [(0, 1), (1, 3)]),
    ("ուժ", "u ʒ", [(0, 2), (2, 3)]),
    ("ուսանող", "u s a n o ʀ", [(0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)]),
    ("որդի", "v o ɹ d i", [(0, 1), (0, 1), (1, 2), (2, 3), (3, 4)]),
    ("ոչ", "v o tʃʰ", [(0, 1), (0, 1), (1, 2)]),
    ("երկու", "j e ɹ k u", [(0, 1), (0, 1), (1, 2), (2, 3), (3, 5)]),
    ("և", "j e v", [(0, 1), (0, 1), (0, 1)]),
    ("բարև", "b a ɹ e v", [(0, 1), (1, 2), (2, 3), (3, 4), (3, 4)]),
    ("առու", "a r u", [(0, 1), (1, 2), (2, 4)]),
    ("արու", "a ɹ u", [(0, 1), (1, 2), (2, 4)]),
    ("բեռ", "b e r", [(0, 1), (1, 2), (2, 3)]),
    ("բեր", "b e ɹ", [(0, 1), (1, 2), (2, 3)]),
    ("խոտ", "χ o t", [(0, 1), (1, 2), (2, 3)]),
    ("հոտ", "h o t", [(0, 1), (1, 2), (2, 3)]),
    ("թեյ", "tʰ e j", [(0, 1), (1, 2), (2, 3)]),
    ("տուն", "t u n", [(0, 1), (1, 3), (3, 4)]),
    ("դուռ", "d u r", [(0, 1), (1, 3), (3, 4)]),
    ("փակել", "pʰ a k e l", [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]),
    ("պահել", "p a h e l", [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]),
    ("բահ", "b a h", [(0, 1), (1, 2), (2, 3)]),
    ("քար", "kʰ a ɹ", [(0, 1), (1, 2), (2, 3)]),
    ("կին", "k i n", [(0, 1), (1, 2), (2, 3)]),
    ("գին", "ɡ i n", [(0, 1), (1, 2), (2, 3)]),
    ("ծառ", "ts a r", [(0, 1), (1, 2), (2, 3)]),
    ("ցուրտ", "tsʰ u ɹ t", [(0, 1), (1, 3), (3, 4), (4, 5)]),
    ("ձու", "dz u", [(0, 1), (1, 3)]),
    ("ջուր", "dʒ u ɹ", [(0, 1), (1, 3), (3, 4)]),
    ("ճաշ", "tʃ a ʃ", [(0, 1), (1, 2), (2, 3)]),
    ("չար", "tʃʰ a ɹ", [(0, 1), (1, 2), (2, 3)]),
    ("խնձոր", "χ n dz o ɹ", [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]),
    ("ընկեր", "ə n k e ɹ", [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]),
    ("մայր", "m aɪ ɹ", [(0, 1), (1, 3), (3, 4)]),
]


@pytest.mark.parametrize(("word", "phones", "spans"), GOLDEN, ids=[item[0] for item in GOLDEN])
def test_golden_word_gives_expected_phones_and_spans(pack, word, phones, spans):
    result = pack.g2p().to_phones(word)

    assert " ".join(phone.ipa for phone in result) == phones
    assert [(phone.char_start, phone.char_end) for phone in result] == spans


def test_digraph_span_covers_both_letters(pack):
    phones = pack.g2p().to_phones("տուն")

    vowel = phones[1]
    assert vowel.ipa == "u"
    assert (vowel.char_start, vowel.char_end) == (1, 3)


def test_epenthetic_vowel_gets_zero_width_span(pack):
    phones = pack.g2p().to_phones("գնում")

    schwa = next(phone for phone in phones if phone.ipa == "ə")
    assert schwa.char_start == schwa.char_end


def test_all_phones_belong_to_inventory(pack):
    for word, _, _ in GOLDEN:
        for phone in pack.g2p().to_phones(word):
            assert pack.inventory.has(phone.ipa), f"{word}: {phone.ipa} вне инвентаря"


def test_word_index_grows_across_phrase(pack):
    phones = pack.g2p().to_phones("Ես թեյ եմ ուզում")

    assert sorted({phone.word_idx for phone in phones}) == [0, 1, 2, 3]


def test_spans_point_at_source_letters(pack):
    text = "Ես թեյ եմ"
    for phone in pack.g2p().to_phones(text):
        fragment = text[phone.char_start : phone.char_end]
        assert fragment == "" or not fragment.isspace()

import pandas as pd
import pytest

from src.data import clean, sample_and_split
from src.preprocess import duplicate_key, for_baseline, for_transformer, tr_lower
from src.settings import LABELS


@pytest.mark.parametrize(("original", "expected"), [
    ("IŞIK", "ışık"), ("İSTANBUL", "istanbul"), ("I\u0307ZMİR", "izmir"),
    ("i\u0307yi", "iyi"),
])
def test_turkish_lower(original, expected):
    assert tr_lower(original) == expected


def test_text_normalization_preserves_sentiment_signals():
    text = "<b>Çooook</b> güzel değil! @magaza https://example.org Hiç yok, asla. 😞"
    assert for_baseline(text) == "çok güzel değil! hiç yok, asla. 😞"
    assert for_transformer(text) == "Çooook güzel değil! Hiç yok, asla. 😞"


def test_rating_and_contact_fields_are_removed():
    text = "Kutu hasarlı. 1 yıldız. 5 üzerinden 1, 1/5. Merhaba a@example.org 0555 313 22 33."
    result = for_transformer(text)
    assert "yıldız" not in result
    assert "5 üzerinden" not in result
    assert "/" not in result
    assert "@" not in result
    assert "0555" not in result


def test_clean_removes_duplicates_and_conflicting_groups():
    samples = [
        ("Uzun bir yorum", "POSITIVE"), ("UZUN BİR YORUM!", "POSITIVE"),
        ("Başka yorum", "NEGATIVE"), ("Başka yorum.", "POSITIVE"),
        ("  ", "NEUTRAL"), ("iyi", "POSITIVE"),
    ]
    frame, stats = clean(({"text": text, "label": label} for text, label in samples), 8, 1000)
    assert frame.text.tolist() == ["Uzun bir yorum"]
    assert stats["duplicate_rows_removed"] == 1
    assert stats["conflicting_rows"] == 2
    assert stats["empty"] == stats["short"] == 1
    assert duplicate_key("IŞIK!") == duplicate_key("ışık.")


def test_split_stratification_and_no_overlap():
    rows = [
        {"id": f"{index}-{label}", "text": f"Yorum {index} {label}", "label": label}
        for label, count in zip(LABELS, (100, 150, 250), strict=True)
        for index in range(count)
    ]
    all_rows = pd.DataFrame(rows)
    splits = sample_and_split(all_rows, 400, 0.1, 0.1, 42)
    assert [len(split) for split in splits.values()] == [320, 40, 40]
    ids = [set(split.id) for split in splits.values()]
    assert len(set.union(*ids)) == 400
    for split in splits.values():
        assert split.label.value_counts(normalize=True).to_dict() == {
            "NEGATIVE": 0.2, "NEUTRAL": 0.3, "POSITIVE": 0.5,
        }
    run_again = sample_and_split(all_rows, 400, 0.1, 0.1, 42)
    assert splits["test"].equals(run_again["test"])

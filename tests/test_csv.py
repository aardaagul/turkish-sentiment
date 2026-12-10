import pytest

from app.csv_tools import make_results, read_reviews


def test_input_csv_and_order():
    assert read_reviews('text;id\r\n"güzel; geldi";1\r\n"bitti\ndün";2'.encode("utf-8-sig")) == [
        "güzel; geldi", "bitti\ndün",
    ]


@pytest.mark.parametrize("payload", [b"other\nhello", b"text\n", b'text\n"\n', b'text\n"   "\n', b"text\n\xff"])
def test_invalid_csv(payload):
    with pytest.raises(ValueError):
        read_reviews(payload)


def test_export_is_safe_for_spreadsheets():
    scores = {"NEGATIVE": 0.1, "NEUTRAL": 0.2, "POSITIVE": 0.7}
    result = {"label": "POSITIVE", "confidence": 0.7, "scores": scores, "model_version": "v1"}
    exported = make_results(["=1+1"], [result])
    assert exported.startswith(b"\xef\xbb\xbf")
    assert "'=1+1,POSITIVE,0.7,0.1,0.2,0.7,v1" in exported.decode("utf-8-sig")

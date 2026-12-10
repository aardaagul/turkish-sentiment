import csv
from io import StringIO

from src.settings import MAX_TEXT

MAX_CSV_ROWS = 500
MAX_CSV_BYTES = 2_000_000


def read_reviews(payload):
    if len(payload) > MAX_CSV_BYTES:
        raise ValueError("CSV dosyası en fazla 2 MB olabilir.")
    try:
        source = StringIO(payload.decode("utf-8-sig"), newline="")
    except UnicodeDecodeError as error:
        raise ValueError("CSV dosyasını UTF-8 olarak kaydedin.") from error

    try:
        header = source.readline()
        source.seek(0)
        dialect = csv.Sniffer().sniff(header, delimiters=",;") if any(c in header for c in ",;") else "excel"
        reader = csv.DictReader(source, dialect=dialect, strict=True)
        names = reader.fieldnames or []
        if names.count("text") != 1:
            raise ValueError("CSV başlığında bir tane text sütunu olmalı.")
        texts = []
        for row in reader:
            if None in row or row["text"] is None:
                raise ValueError(f"{reader.line_num}. satır başlıkla uyumlu değil.")
            if len(texts) == MAX_CSV_ROWS:
                raise ValueError("Bir dosyada en fazla 500 yorum olabilir.")
            text = row["text"]
            if not text.strip() or len(text) > MAX_TEXT:
                raise ValueError(f"{reader.line_num}. satır 1 ile {MAX_TEXT} karakter arasında olmalı.")
            texts.append(text.strip())
    except csv.Error as error:
        raise ValueError("CSV içeriği okunamadı. Ayırıcı ve tırnakları kontrol edin.") from error
    if not texts:
        raise ValueError("CSV dosyasında yorum bulunamadı.")
    return texts


def make_results(texts, predictions):
    destination = StringIO(newline="")
    writer = csv.writer(destination)
    writer.writerow(["text", "label", "confidence", "negative", "neutral", "positive", "model_version"])
    for text, prediction in zip(texts, predictions, strict=True):
        # Spreadsheet programs may interpret uploaded values as formulas.
        safe_text = "'" + text if text.lstrip().startswith(("=", "@", "+", "-")) else text
        scores = prediction["scores"]
        writer.writerow([
            safe_text, prediction["label"], prediction["confidence"],
            scores["NEGATIVE"], scores["NEUTRAL"], scores["POSITIVE"], prediction["model_version"],
        ])
    return destination.getvalue().encode("utf-8-sig")

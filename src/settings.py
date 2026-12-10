import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
LABELS = ("NEGATIVE", "NEUTRAL", "POSITIVE")
MAX_TEXT = 1000
MAX_BATCH = 64
MODEL_IDS = ("lr", "svm", "electra", "berturk")
MODEL_NAMES = {"lr": "TF-IDF + LR", "svm": "TF-IDF + Linear SVM", "electra": "ELECTRA-small", "berturk": "BERTurk"}


def config():
    import yaml

    return yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

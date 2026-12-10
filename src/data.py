import hashlib
import json
from urllib.request import urlretrieve

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocess import duplicate_key, for_transformer
from src.settings import LABELS, PROCESSED, RAW, config, sha256, write_json


def download_raw(settings):
    RAW.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/datasets/{settings['id']}/resolve/{settings['revision']}"
    paths = [RAW / name for name in settings["files"]]
    for path in paths:
        expected = settings["sha256"][path.name]
        if not path.exists():
            pending = path.with_suffix(".download")
            urlretrieve(f"{base}/{settings['subset']}/{path.name}", pending)
            if sha256(pending) != expected:
                raise ValueError(f"Kaynak dosyanın SHA-256 değeri uyuşmuyor: {path.name}")
            pending.replace(path)
        elif sha256(path) != expected:
            raise ValueError(f"Ham veri dosyasının SHA-256 değeri uyuşmuyor: {path.name}")
    return paths


def read_raw(paths, stars):
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                rating = row["label"]
                # SentiTurca JSONL stores zero-based class IDs or named star labels.
                points = int(rating[0]) if isinstance(rating, str) and rating.endswith("_star") else int(rating) + 1
                yield {"text": row["text"], "label": stars[points]}


def clean(rows, min_chars, max_chars):
    frame = pd.DataFrame(rows, columns=["text", "label"])
    frame["text"] = frame["text"].fillna("").map(for_transformer)
    frame["key"] = frame["text"].map(duplicate_key)
    lengths = frame["text"].str.len()
    valid = frame.loc[lengths.between(min_chars, max_chars) & frame["key"].ne("")]
    conflicting = valid.groupby("key")["label"].nunique().gt(1)
    agreed = valid.loc[~valid["key"].isin(conflicting[conflicting].index)]
    unique = agreed.drop_duplicates("key").copy()
    unique["id"] = unique["key"].map(lambda key: hashlib.sha256(key.encode()).hexdigest())
    stats = {
        "raw_rows": len(frame),
        "empty": int(lengths.eq(0).sum()),
        "short": int(lengths.between(1, min_chars - 1).sum()),
        "over_limit": int(lengths.gt(max_chars).sum()),
        "filtered_total": int(len(frame) - len(valid)),
        "conflicting_groups": int(conflicting.sum()),
        "conflicting_rows": int(len(valid) - len(agreed)),
        "duplicate_rows_removed": int(len(agreed) - len(unique)),
        "usable_rows": len(unique),
        "distributions_before": frame["label"].value_counts().to_dict(),
        "distributions_usable": unique["label"].value_counts().to_dict(),
    }
    return unique[["id", "text", "label"]], stats


def sample_and_split(frame, sample_size, validation, test, seed):
    if sample_size < len(frame):
        frame, _ = train_test_split(frame, train_size=sample_size, stratify=frame["label"], random_state=seed)
    train, held = train_test_split(frame, test_size=validation + test, stratify=frame["label"], random_state=seed)
    val, test_frame = train_test_split(
        held, test_size=test / (validation + test), stratify=held["label"], random_state=seed
    )
    splits = {"train": train, "validation": val, "test": test_frame}
    sets = [set(part["id"]) for part in splits.values()]
    if len(set.union(*sets)) != sum(map(len, sets)):
        raise ValueError("Veri bölmeleri çakışıyor.")
    if any(set(part["label"]) != set(LABELS) for part in splits.values()):
        raise ValueError("Her bölmede üç sınıfın da bulunması gerekir.")
    return splits


def load_split(name):
    return pd.read_json(PROCESSED / f"{name}.jsonl", lines=True, dtype={"id": str, "text": str, "label": str})


def main():
    settings = config()
    data = settings["dataset"]
    file_paths = download_raw(data)
    frame, stats = clean(read_raw(file_paths, data["star_labels"]), data["min_chars"], data["max_chars"])
    splits = sample_and_split(frame, data["sample_size"], **settings["split"], seed=settings["seed"])
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_json(PROCESSED / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
    stats["splits"] = {name: part["label"].value_counts().to_dict() for name, part in splits.items()}
    stats["source_sha256"] = {path.name: sha256(path) for path in file_paths}
    stats["split_sha256"] = {name: sha256(PROCESSED / f"{name}.jsonl") for name in splits}
    write_json(PROCESSED / "manifest.json", stats)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

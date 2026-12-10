import argparse
import os
import platform
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from threadpoolctl import threadpool_limits

from src.data import load_split
from src.predict import load_model
from src.settings import (
    LABELS,
    MODEL_IDS,
    MODEL_NAMES,
    MODELS,
    PROCESSED,
    REPORTS,
    config,
    read_json,
    sha256,
    write_json,
)

TR_LABELS = ("Olumsuz", "Nötr", "Olumlu")
DIAGNOSTICS = [
    ("Kötü değil.", "POSITIVE"), ("Güzel değil.", "NEGATIVE"),
    ("Harika, kutu bile ezik geldi.", "NEGATIVE"),
    ("Güzel ama bu fiyata değmez.", "NEGATIVE"),
    ("Ürün bugün teslim edildi.", "NEUTRAL"),
    ("Kolay kuruldu, çok memnunum!", "POSITIVE"),
]


def measure(model, texts, repeats):
    model.probabilities(texts[:4])
    values = {}
    for name, batches in (("single", [[text] for text in texts]), ("batch", [texts])):
        elapsed = []
        for _ in range(repeats):
            start = perf_counter()
            for batch in batches:
                model.probabilities(batch)
            elapsed.append((perf_counter() - start) * 1000 / len(texts))
        values[f"{name}_ms_per_sample"] = float(np.median(elapsed))
    return values


def plot_confusions(results):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#15372f"})
    figure, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 3.9), squeeze=False)
    for axis, (name, result) in zip(axes[0], results.items(), strict=True):
        grid = np.asarray(result["matrix"])
        axis.imshow(grid, cmap="Greens", vmin=0, vmax=grid.max())
        for (row, column), count in np.ndenumerate(grid):
            color = "white" if count > grid.max() * 0.55 else "#15372f"
            axis.text(column, row, f"{count:,}".replace(",", "."), ha="center", va="center", color=color)
        axis.set(xticks=range(3), yticks=range(3), xticklabels=TR_LABELS, yticklabels=TR_LABELS,
                 title=MODEL_NAMES[name], xlabel="Model tahmini", ylabel="Yıldızdan türetilen etiket")
    figure.tight_layout()
    path = REPORTS / "figures" / "confusion.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def paired_ci(expected, first, second, seed):
    # Stratified paired bootstrap: each replicate reuses the same sampled rows for both models.
    rng = np.random.default_rng(seed)
    encode = {label: index for index, label in enumerate(LABELS)}
    actual = np.array([encode[label] for label in expected])
    pairs = [actual * 3 + np.array([encode[label] for label in output]) for output in (first, second)]
    groups = [np.flatnonzero(actual == index) for index in range(3)]
    deltas = []
    for _ in range(2000):
        indexes = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in groups])
        scores = []
        for outcomes in pairs:
            matrix = np.bincount(outcomes[indexes], minlength=9).reshape(3, 3)
            scores.append(np.mean(2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))))
        deltas.append(scores[0] - scores[1])
    return np.quantile(deltas, [0.025, 0.975]).tolist()


def metadata_for(names):
    fingerprints = read_json(PROCESSED / "manifest.json")["split_sha256"]
    for split, expected in fingerprints.items():
        if sha256(PROCESSED / f"{split}.jsonl") != expected:
            raise ValueError(f"Veri bölmesi değişmiş: {split}")
    runs = {name: read_json(MODELS / name / "run.json") for name in names}
    for name, run in runs.items():
        weights = "model.safetensors" if name in ("electra", "berturk") else "model.joblib"
        if run["splits"] != fingerprints or run["weights_sha256"] != sha256(MODELS / name / weights):
            raise ValueError(f"Deney ve veri/ağırlık özetleri uyuşmuyor: {name}")
    return runs


def main():
    parser = argparse.ArgumentParser(description="Aynı ayrılmış test kümesinde model değerlendirmesi")
    parser.add_argument("--models", nargs="+", choices=MODEL_IDS, default=["lr", "svm", "electra"])
    options = parser.parse_args()
    names = list(dict.fromkeys(options.models))
    settings = config()
    speed = settings["evaluation"]
    os.environ["SENTIMENT_CPU_THREADS"] = str(speed["cpu_threads"])
    runs = metadata_for(names)
    selected = max(names, key=lambda name: runs[name]["validation_macro_f1"])
    print(f"Doğrulama kümesi seçimi: {selected}", flush=True)
    test = load_split("test")
    texts, expected = test.text.tolist(), test.label.tolist()
    sample = test.sample(n=min(len(test), speed["benchmark_samples"]), random_state=settings["seed"]).text.tolist()
    results, predictions, probes = {}, {}, {}
    with threadpool_limits(limits=speed["cpu_threads"]):
        for name in names:
            print(f"CPU testi: {name}", flush=True)
            model = load_model(MODELS, name)
            output = []
            for offset in range(0, len(texts), 64):
                output.extend(result["label"] for result in model.predict(texts[offset:offset + 64]))
            predictions[name] = output
            scores = classification_report(expected, output, labels=LABELS, output_dict=True, zero_division=0)
            artifacts = MODELS / name
            results[name] = {
                **runs[name],
                "accuracy": float(accuracy_score(expected, output)),
                "macro_f1": float(scores["macro avg"]["f1-score"]),
                "by_class": {label: scores[label] for label in LABELS},
                "matrix": confusion_matrix(expected, output, labels=LABELS).tolist(),
                "size_mb": sum(file.stat().st_size for file in artifacts.iterdir() if file.is_file()) / 1e6,
                **measure(model, sample, speed["benchmark_repeats"]),
            }
            probes[name] = model.predict([example[0] for example in DIAGNOSTICS])

    comparison_ci = {
        deep: {
            name: paired_ci(expected, predictions[deep], predictions[name], settings["seed"])
            for name in ("lr", "svm") if name in predictions
        }
        for deep in ("electra", "berturk") if deep in predictions
    }
    write_json(REPORTS / "metrics.json", {
        "selected": selected,
        "labels": LABELS,
        "test_rows": len(test),
        "cpu": platform.processor() or platform.machine(),
        "benchmark": {**speed, "actual_samples": len(sample)},
        "transformer_macro_f1_delta_95_ci": comparison_ci,
        "models": results,
        "probes": [
            {"text": text, "expected": label, "predictions": {name: probes[name][index]["label"] for name in names}}
            for index, (text, label) in enumerate(DIAGNOSTICS)
        ],
    })
    plot_confusions(results)
    write_json(MODELS / "selection.json", {"selected": selected})
    wrong = test.assign(predicted=predictions[selected]).query("label != predicted").copy()
    # Keep source review text local. Public error-analysis notes use paraphrases.
    inspected = wrong.sample(n=min(len(wrong), 36), random_state=settings["seed"])
    path = REPORTS / "local" / "errors.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    inspected.to_csv(path, index=False, encoding="utf-8-sig")
    write_json(REPORTS / "data_manifest.json", read_json(PROCESSED / "manifest.json"))
    print("Raporlar yazıldı.", flush=True)


if __name__ == "__main__":
    main()

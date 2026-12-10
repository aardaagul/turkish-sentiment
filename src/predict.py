import os
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from src.preprocess import for_transformer
from src.settings import LABELS, MODEL_IDS, MODEL_NAMES, MODELS, read_json


class TransformerCPU:
    def __init__(self, path, max_length):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(int(os.environ.get("SENTIMENT_CPU_THREADS", "4")))
        self.torch = torch
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True
        ).eval()
        self.columns = [self.model.config.label2id[label] for label in LABELS]

    def predict_proba(self, texts):
        with self.torch.inference_mode():
            results = []
            for offset in range(0, len(texts), 16):
                inputs = self.tokenizer(
                    [for_transformer(text) for text in texts[offset:offset + 16]],
                    padding=True, truncation=True, max_length=self.max_length, return_tensors="pt",
                )
                logits = self.model(**inputs).logits[:, self.columns]
                results.append(logits.softmax(dim=1).numpy())
        return np.concatenate(results)


@dataclass
class LoadedModel:
    id: str
    version: str
    classifier: object

    def probabilities(self, texts):
        values = self.classifier.predict_proba(texts)
        if self.id in ("lr", "svm"):
            columns = list(self.classifier.classes_)
            values = values[:, [columns.index(label) for label in LABELS]]
        return values

    def predict(self, texts):
        results = []
        for probabilities in self.probabilities(texts):
            label = LABELS[int(probabilities.argmax())]
            scores = dict(zip(LABELS, map(float, probabilities), strict=True))
            results.append({"label": label, "confidence": scores[label], "scores": scores,
                            "model_version": self.version})
        return results


class ModelStore:
    def __init__(self, models, selected):
        if selected not in models:
            raise ValueError(f"Seçili model bulunamadı: {selected}")
        self.models = models
        self.selected = selected

    def metadata(self):
        return {
            "selected": self.selected,
            "labels": list(LABELS),
            "models": [
                {"id": model.id, "name": MODEL_NAMES[model.id], "version": model.version}
                for model in self.models.values()
            ],
        }


def load_model(root, model_id):
    path = root / model_id
    info = read_json(path / "run.json")
    if model_id in ("electra", "berturk"):
        classifier = TransformerCPU(path, info["parameters"]["max_length"])
    else:
        classifier = joblib.load(path / "model.joblib")
    return LoadedModel(model_id, info["version"], classifier)


def load_store():
    root = Path(os.environ.get("SENTIMENT_MODEL_DIR", MODELS))
    selection = root / "selection.json"
    selected = os.environ.get("SENTIMENT_MODEL")
    if selected is None and selection.exists():
        selected = read_json(selection)["selected"]
    models = {
        name: load_model(root, name)
        for name in MODEL_IDS
        if (root / name / "run.json").is_file()
    }
    if not models:
        raise RuntimeError("Model dosyası bulunamadı. Modelle birlikte gelen kurulum adımlarını izleyin.")
    if selected is None:
        raise RuntimeError("Model seçimi eksik. src.evaluate çalıştırın veya SENTIMENT_MODEL ayarlayın.")
    return ModelStore(models, selected)

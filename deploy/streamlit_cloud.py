# ruff: noqa: E402
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import streamlit as st
from pydantic import ValidationError
from tokenizers import Tokenizer

# Streamlit adds the entrypoint directory to sys.path.
root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)

from app.api import BatchInput, SingleInput
from app.demo import render
from src.fetch_models import ALLOWED, install_assets
from src.predict import LoadedModel, ModelStore, load_model
from src.preprocess import for_transformer
from src.settings import MODELS, REPORTS, read_json

ASSET = Path(__file__).with_name("electra_onnx.json")


class OnnxElectra:
    def __init__(self, path, max_length):
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(
            pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]",
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"],
        )

    def predict_proba(self, texts):
        probabilities = []
        for offset in range(0, len(texts), 16):
            encodings = self.tokenizer.encode_batch(
                [for_transformer(text) for text in texts[offset:offset + 16]],
            )
            inputs = {
                "input_ids": np.asarray([item.ids for item in encodings], dtype=np.int64),
                "attention_mask": np.asarray([item.attention_mask for item in encodings], dtype=np.int64),
                "token_type_ids": np.asarray([item.type_ids for item in encodings], dtype=np.int64),
            }
            logits, = self.session.run(None, inputs)
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            probabilities.append(exp / exp.sum(axis=1, keepdims=True))
        return np.concatenate(probabilities)


def cache_root():
    override = os.environ.get("SENTIMENT_CLOUD_CACHE")
    if override:
        return Path(override)
    local = MODELS / "community-cloud"
    try:
        local.mkdir(parents=True, exist_ok=True)
        probe = local / ".writable"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
        return local
    except OSError:
        return Path(tempfile.gettempdir()) / "turkish-sentiment-community-cloud"


@st.cache_resource(show_spinner=False)
def cloud_store():
    root = cache_root()
    assets = read_json(REPORTS / "release_assets.json")["assets"]
    assets["electra_onnx"] = read_json(ASSET)
    groups = ("baselines", "electra_onnx")
    if any(not (root / file).is_file() for group in groups for file in ALLOWED[group]):
        install_assets(assets, root, groups)
    path = root / "electra_onnx"
    run = read_json(path / "run.json")
    models = {name: load_model(root, name) for name in ("lr", "svm")}
    models["electra"] = LoadedModel(
        "electra", run["version"], OnnxElectra(path, run["parameters"]["max_length"]),
    )
    return ModelStore(models, "electra")


def cloud_call(path, payload=None):
    try:
        store = cloud_store()
    except (OSError, ValueError) as error:
        raise ValueError("Modeller yüklenemedi. Biraz sonra tekrar deneyebilirsin.") from error
    if path == "/model-info":
        return store.metadata()
    schema = SingleInput if path == "/predict" else BatchInput
    try:
        body = schema.model_validate(payload)
    except ValidationError as error:
        raise ValueError("Metin sınırlarını kontrol et.") from error
    model = store.models.get(body.model or store.selected)
    if model is None:
        raise ValueError("Seçtiğin model bu oturumda kullanılamıyor.")
    if isinstance(body, SingleInput):
        return model.predict([body.text])[0]
    return {"results": model.predict(body.texts)}


if __name__ == "__main__":
    render(cloud_call)

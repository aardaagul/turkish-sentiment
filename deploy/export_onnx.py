"""Export the released ELECTRA checkpoint for the Community Cloud demo."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import onnx
import torch

from src.predict import load_model
from src.settings import LABELS, MODELS, REPORTS, ROOT, sha256, write_json

INPUTS = ("input_ids", "attention_mask", "token_type_ids")


class ExportElectra(torch.nn.Module):
    def __init__(self, trained):
        super().__init__()
        self.model = trained
        self.label_columns = [trained.config.label2id[label] for label in LABELS]

    def forward(self, input_ids, attention_mask, token_type_ids):
        logits = self.model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
        ).logits
        return logits[:, self.label_columns]


def main():
    src = MODELS / "electra"
    trained = load_model(MODELS, "electra").classifier
    batch = trained.tokenizer(
        ["Ürün beklentimi karşıladı.", "Kutu açılmış halde geldi."],
        padding=True, return_tensors="pt",
    )
    artifacts = REPORTS / "local"
    artifacts.mkdir(exist_ok=True)
    asset = artifacts / "turkish-sentiment-electra-onnx-v1.0.0.zip"
    with TemporaryDirectory() as temp:
        model = Path(temp) / "model.onnx"
        shapes = {key: {0: "batch", 1: "sequence"} for key in INPUTS}
        with torch.inference_mode():
            torch.onnx.export(
                ExportElectra(trained.model).eval(), tuple(batch[key] for key in INPUTS),
                model, input_names=list(INPUTS), output_names=["logits"], opset_version=17,
                dynamic_axes={**shapes, "logits": {0: "batch"}}, dynamo=False,
            )
        onnx.checker.check_model(model)
        with ZipFile(asset, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            archive.write(model, "electra_onnx/model.onnx")
            archive.write(src / "tokenizer.json", "electra_onnx/tokenizer.json")
            archive.write(src / "run.json", "electra_onnx/run.json")
            for name in ("MODEL_LICENSE.md", "licenses/dbmdz-MIT.txt"):
                archive.write(ROOT / name, name)
    write_json(Path(__file__).with_name("electra_onnx.json"), {
        "filename": asset.name, "bytes": asset.stat().st_size, "sha256": sha256(asset),
        "source_weights_sha256": sha256(src / "model.safetensors"),
    })
    print(asset)


if __name__ == "__main__":
    main()

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

from src.settings import MODELS, REPORTS, read_json, sha256, write_json

DOWNLOADS = "https://github.com/aardaagul/turkish-sentiment/releases/download/v1.0.0"
ALLOWED = {
    "baselines": {"lr/run.json", "lr/model.joblib", "svm/run.json", "svm/model.joblib", "MODEL_LICENSE.md"},
    "electra": {"electra/run.json", "electra/config.json", "electra/model.safetensors", "electra/tokenizer.json",
                "electra/tokenizer_config.json", "electra/special_tokens_map.json", "electra/vocab.txt",
                "MODEL_LICENSE.md", "licenses/dbmdz-MIT.txt"},
    "electra_onnx": {"electra_onnx/model.onnx", "electra_onnx/tokenizer.json", "electra_onnx/run.json",
                     "MODEL_LICENSE.md", "licenses/dbmdz-MIT.txt"},
}


def install_assets(assets, destination, groups):
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination, prefix=".release-") as temp:
        stage = Path(temp)
        for group in groups:
            item = assets[group]
            archive = stage / item["filename"]
            print(f"İndiriliyor: {item['filename']}", flush=True)
            urlretrieve(f"{DOWNLOADS}/{item['filename']}", archive)
            if sha256(archive) != item["sha256"]:
                raise ValueError(f"Arşiv SHA-256 doğrulanamadı: {archive.name}")
            with ZipFile(archive) as bundle:
                names = bundle.namelist()
                if set(names) != ALLOWED[group] or len(names) != len(ALLOWED[group]):
                    raise ValueError(f"Arşiv içeriği beklenen model dosyalarıyla uyuşmuyor: {archive.name}")
                bundle.extractall(stage)

        files = set().union(*(ALLOWED[group] for group in groups))
        for name in sorted(files):
            current = destination / name
            if current.is_file() and sha256(current) != sha256(stage / name):
                raise FileExistsError(f"Var olan model dosyası farklı: {current}. --output ile yeni klasör seçin.")
        for name in sorted(files):
            target = destination / name
            if not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(stage / name, target)


def fetch(assets, destination, baseline_only):
    groups = ("baselines",) if baseline_only else ("baselines", "electra")
    install_assets(assets["assets"], destination, groups)
    selected = assets["baseline_selected"] if baseline_only else assets["selected"]
    write_json(destination / "selection.json", {"selected": selected})
    print(f"Hazır: {destination} · {selected}")


def main():
    parser = argparse.ArgumentParser(description="GitHub Release model ağırlıklarını doğrulayarak kur")
    parser.add_argument("--baseline-only", action="store_true", help="Yalnızca klasik modelleri indir")
    parser.add_argument("--output", type=Path, default=MODELS, help="Model klasörü (varsayılan models/)")
    options = parser.parse_args()
    fetch(read_json(REPORTS / "release_assets.json"), options.output, options.baseline_only)


if __name__ == "__main__":
    main()

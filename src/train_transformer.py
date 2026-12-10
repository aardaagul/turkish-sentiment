import argparse
import os
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.data import load_split
from src.settings import LABELS, MODELS, PROCESSED, config, read_json, sha256, write_json


class EncodedReviews(torch.utils.data.Dataset):
    def __init__(self, frame, tokenizer, max_length):
        self.encoded = tokenizer(frame.text.tolist(), truncation=True, max_length=max_length)
        self.labels = frame.label.map({label: i for i, label in enumerate(LABELS)}).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {**{name: values[index] for name, values in self.encoded.items()}, "labels": self.labels[index]}


def compute_metrics(result):
    logits, labels = result
    predictions = np.argmax(logits, axis=1)
    return {"macro_f1": float(f1_score(labels, predictions, labels=range(len(LABELS)),
                                        average="macro", zero_division=0))}


def main():
    parser = argparse.ArgumentParser(description="Türkçe transformer için üç sınıflı ince ayar")
    parser.add_argument("--model", choices=("electra", "berturk"), default="electra")
    parser.add_argument("--cpu", action="store_true", help="CUDA yerine CPU kullan")
    options = parser.parse_args()
    if not options.cpu and not torch.cuda.is_available():
        parser.error("CUDA bulunamadı. Colab GPU not defterini kullanın veya --cpu belirtin.")

    settings = config()
    params = settings["transformer"]
    profiles = params.pop("profiles")
    params.update(profiles[options.model])
    if options.cpu:
        torch.set_num_threads(params["cpu_threads"])
    seed = settings["seed"]
    set_seed(seed)
    mixed = not options.cpu and torch.cuda.is_bf16_supported()
    device = (platform.processor() or platform.machine()) if options.cpu else torch.cuda.get_device_name()
    print(f"Eğitim aygıtı: {device} · BF16: {mixed}", flush=True)

    cache = MODELS / f"{options.model}-base"
    cached_weights = cache / "model.safetensors"
    if cached_weights.is_file() and sha256(cached_weights) != params["sha256"]:
        raise ValueError(f"Başlangıç ağırlığının SHA-256 değeri uyuşmuyor: {cached_weights}")
    source = str(cache) if cached_weights.is_file() else params["id"]
    base = {"revision": params["revision"]} if source == params["id"] else {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(source, **base)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, **base, use_safetensors=True, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={label: i for i, label in enumerate(LABELS)},
    )
    train = EncodedReviews(load_split("train"), tokenizer, params["max_length"])
    val = EncodedReviews(load_split("validation"), tokenizer, params["max_length"])
    output = MODELS / options.model
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f"{options.model}-", dir=MODELS) as temporary:
        args = TrainingArguments(
            output_dir=temporary, seed=seed, data_seed=seed,
            learning_rate=params["learning_rate"], num_train_epochs=params["epochs"],
            weight_decay=params["weight_decay"], warmup_ratio=params["warmup_ratio"],
            per_device_train_batch_size=params["batch_size"],
            per_device_eval_batch_size=params["batch_size"] * 2,
            eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
            metric_for_best_model="macro_f1", greater_is_better=True, save_only_model=True,
            save_total_limit=1, report_to="none", logging_steps=50, use_cpu=options.cpu,
            bf16=mixed, tf32=mixed, group_by_length=True, optim="adamw_torch", disable_tqdm=not os.isatty(1),
        )
        trainer = Trainer(
            model=model, args=args, train_dataset=train, eval_dataset=val,
            processing_class=tokenizer, compute_metrics=compute_metrics,
            data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if mixed else None),
        )
        start = perf_counter()
        trainer.train()
        training_seconds = perf_counter() - start
        trainer.save_model(output)
        tokenizer.save_pretrained(output)
        logs = [item for item in trainer.state.log_history if "eval_macro_f1" in item]
        # TrainingArguments pickle and scratch states are redundant for inference.
        (output / "training_args.bin").unlink(missing_ok=True)
        write_json(output / "run.json", {
            "version": f"{options.model}-v1",
            "training_seconds": training_seconds,
            "validation_macro_f1": float(trainer.state.best_metric),
            "parameters": params,
            "device": device,
            "dtype": "bf16 mixed" if mixed else "float32",
            "torch": torch.__version__,
            "seed": seed,
            "epochs": logs,
            "weights_sha256": sha256(output / "model.safetensors"),
            "splits": read_json(PROCESSED / "manifest.json")["split_sha256"],
        })


if __name__ == "__main__":
    main()

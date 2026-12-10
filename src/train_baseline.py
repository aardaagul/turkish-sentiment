import platform
from time import perf_counter

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data import load_split
from src.preprocess import for_baseline
from src.settings import LABELS, MODELS, PROCESSED, config, read_json, sha256, write_json


def vectorizers(settings):
    shared = {"preprocessor": for_baseline, "lowercase": False, "min_df": settings["min_df"],
              "max_features": settings["max_features"], "sublinear_tf": True}
    return {
        "word": TfidfVectorizer(
            **shared, ngram_range=tuple(settings["word_ngram"]), token_pattern=r"(?u)\w+|[^\w\s]"
        ),
        "char": TfidfVectorizer(**shared, analyzer="char", ngram_range=tuple(settings["char_ngram"])),
    }


def macro_f1(expected, predicted):
    return float(f1_score(expected, predicted, labels=LABELS, average="macro", zero_division=0))


def main():
    settings = config()
    params = settings["baseline"]
    seed = settings["seed"]
    train, val = load_split("train"), load_split("validation")
    folds = PredefinedSplit(np.repeat([-1, 0], [len(train), len(val)]))
    train_val_texts = list(train.text) + list(val.text)
    train_val_labels = list(train.label) + list(val.label)
    vectors = vectorizers(params)
    classifiers = {
        "lr": LogisticRegression(max_iter=1000, random_state=seed),
        "svm": LinearSVC(random_state=seed),
    }
    for name, estimator in classifiers.items():
        start = perf_counter()
        pipeline = Pipeline([("tfidf", vectors["word"]), ("classifier", estimator)])
        search = GridSearchCV(
            pipeline, {"tfidf": list(vectors.values()), "classifier__C": params["c_values"]},
            scoring="f1_macro", cv=folds, refit=False, error_score="raise", n_jobs=1,
        )
        search.fit(train_val_texts, train_val_labels)
        best = search.best_params_
        pipeline.set_params(**best)
        # SVM probabilities use out-of-fold predictions wholly within train.
        if name == "svm":
            pipeline = CalibratedClassifierCV(
                pipeline, cv=params["calibration_folds"], method="sigmoid", ensemble=False
            )
        pipeline.fit(train.text, train.label)
        training_seconds = perf_counter() - start
        validation = macro_f1(val.label, pipeline.predict(val.text))
        trials = [
            {"analyzer": vector.analyzer, "C": c, "validation_macro_f1": float(score)}
            for vector, c, score in zip(
                search.cv_results_["param_tfidf"], search.cv_results_["param_classifier__C"],
                search.cv_results_["mean_test_score"], strict=True,
            )
        ]
        output = MODELS / name
        output.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, output / "model.joblib", compress=3)
        write_json(output / "run.json", {
            "version": f"tfidf-{name}-v1",
            "training_seconds": training_seconds,
            "validation_macro_f1": validation,
            "parameters": {"analyzer": best["tfidf"].analyzer, "C": best["classifier__C"]},
            "trials": trials,
            "device": platform.processor() or platform.machine(),
            "seed": seed,
            "weights_sha256": sha256(output / "model.joblib"),
            "splits": read_json(PROCESSED / "manifest.json")["split_sha256"],
        })
        print(f"{name}: validation macro-F1={validation:.4f}, training={training_seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()

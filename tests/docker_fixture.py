"""A small synthetic classifier used only to check Docker service wiring."""

from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier

from src.settings import LABELS, write_json

root = Path("/app/models")
output = root / "lr"
output.mkdir(parents=True, exist_ok=True)
fixture = DummyClassifier(strategy="constant", constant="POSITIVE").fit(range(3), LABELS)
joblib.dump(fixture, output / "model.joblib")
write_json(output / "run.json", {"version": "ci-fixture"})
write_json(root / "selection.json", {"selected": "lr"})

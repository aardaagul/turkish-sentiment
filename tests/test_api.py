import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from src.predict import LoadedModel, ModelStore


class FixtureClassifier:
    classes_ = ("POSITIVE", "NEGATIVE", "NEUTRAL")

    def predict_proba(self, texts):
        return np.array([[0.8, 0.1, 0.1] if "güzel" in text else [0.1, 0.7, 0.2] for text in texts])


@pytest.fixture()
def client():
    count = []

    def load():
        count.append(True)
        return ModelStore({"lr": LoadedModel("lr", "tfidf-lr-v1", FixtureClassifier())}, "lr")

    with TestClient(create_app(load)) as test:
        yield test
    assert count == [True]


def test_health_info_and_deterministic_prediction(client):
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/model-info").json()
    assert info["selected"] == "lr"
    assert info["max_text"] == 1000 and info["max_batch"] == 64
    payload = {"text": "çok güzel"}
    first = client.post("/predict", json=payload)
    assert first.status_code == 200
    item = first.json()
    assert item["label"] == "POSITIVE"
    assert sum(item["scores"].values()) == pytest.approx(1.0)
    assert item["confidence"] == item["scores"][item["label"]]
    assert item == client.post("/predict", json=payload).json()


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "  \t\r"}, {"text": "ö" * 1001}, {}, {"text": 1}])
def test_invalid_single_is_private(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert all("input" not in issue for issue in response.json()["detail"])


def test_limits_and_batch_order(client):
    assert client.post("/predict", json={"text": "a" * 1000}).status_code == 200
    assert client.post("/predict/batch", json={"texts": ["iyi"] * 65}).status_code == 422
    assert client.post("/predict/batch", json={"texts": [""]}).status_code == 422
    assert client.post("/predict/batch", json={"texts": []}).status_code == 422
    texts = ["kötü", "güzel"] * 32
    response = client.post("/predict/batch", json={"texts": texts, "model": "lr"})
    assert response.status_code == 200
    assert [item["label"] for item in response.json()["results"]] == ["NEGATIVE", "POSITIVE"] * 32


def test_unavailable_model(client):
    assert client.post("/predict", json={"text": "iyi", "model": "berturk"}).status_code == 503
    assert client.post("/predict", json={"text": "iyi", "model": "other"}).status_code == 422

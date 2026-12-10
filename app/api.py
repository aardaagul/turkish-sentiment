from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import AfterValidator, BaseModel, Field, StringConstraints

from src.predict import load_store
from src.settings import MAX_BATCH, MAX_TEXT


def nonblank(text):
    if not text.strip():
        raise ValueError("Metin boş olamaz.")
    return text.strip()


Text = Annotated[str, StringConstraints(min_length=1, max_length=MAX_TEXT), AfterValidator(nonblank)]
ModelId = Literal["lr", "svm", "electra", "berturk"]


class SingleInput(BaseModel):
    text: Text
    model: ModelId | None = None


class BatchInput(BaseModel):
    texts: Annotated[list[Text], Field(min_length=1, max_length=MAX_BATCH)]
    model: ModelId | None = None


class Prediction(BaseModel):
    label: Literal["NEGATIVE", "NEUTRAL", "POSITIVE"]
    confidence: float
    scores: dict[str, float]
    model_version: str


class BatchOutput(BaseModel):
    results: list[Prediction]


def model_for(request, requested):
    store = request.app.state.models
    name = requested or store.selected
    if name not in store.models:
        raise HTTPException(503, "İstenen model bu çalıştırmada kullanılamıyor.")
    return store.models[name]


def create_app(loader=load_store):
    @asynccontextmanager
    async def lifespan(application):
        application.state.models = loader()
        yield

    app = FastAPI(
        title="Türkçe Duygu Analizi",
        version="1.0.0",
        description="Türkçe ürün yorumlarını olumlu, nötr veya olumsuz olarak sınıflandırır.",
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, error: RequestValidationError):
        # Pydantic's input and context can contain the submitted review.
        details = [{key: item[key] for key in ("loc", "type", "msg")} for item in error.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/model-info")
    def info(request: Request):
        return {**request.app.state.models.metadata(), "max_text": MAX_TEXT, "max_batch": MAX_BATCH}

    @app.post("/predict", response_model=Prediction)
    def predict(body: SingleInput, request: Request):
        return model_for(request, body.model).predict([body.text])[0]

    @app.post("/predict/batch", response_model=BatchOutput)
    def predict_batch(body: BatchInput, request: Request):
        return {"results": model_for(request, body.model).predict(body.texts)}

    return app


app = create_app()

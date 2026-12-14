# FastAPI inference service for the Fashion-MNIST CNN.
#   GET  /health   -> is the model loaded
#   POST /predict  -> {"image": 28x28 floats in [0,1]} -> 10 class probabilities
# Run from the repo root:
#   uvicorn service.main:app --app-dir lab10/src --port 8000

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .model import Classifier
from .preprocess import InputError, input_hash, validate_image
from .request_log import RequestLogger

LAB = Path(__file__).resolve().parents[2]
DEFAULT_LOG = LAB / "logs" / "requests.jsonl"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # load the model once, at startup, not per request
    app.state.model = Classifier()
    app.state.logger = RequestLogger(os.environ.get("LOG_PATH", DEFAULT_LOG))
    yield


app = FastAPI(title="Fashion-MNIST classifier", version="1.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    image: list[list[float]] = Field(description="28x28 grayscale pixels, float in [0, 1] (pixel / 255)")


class PredictResponse(BaseModel):
    probabilities: list[float]
    predicted_class: int
    label: str
    confidence: float
    model_version: str


@app.exception_handler(RequestValidationError)
async def bad_body(request: Request, exc: RequestValidationError):
    # FastAPI's default is 422; the lab asks for clear 400 errors
    problems = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:5]]
    return JSONResponse(status_code=400, content={
        "detail": 'body must be JSON like {"image": [[28 floats in 0..1] x 28 rows]}',
        "problems": problems,
    })


@app.get("/health")
def health(request: Request):
    model = getattr(request.app.state, "model", None)
    return {
        "status": "ok" if model is not None else "loading",
        "model_loaded": model is not None,
        "model_version": model.meta["model_version"] if model else None,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request):
    start = time.perf_counter()
    try:
        image = validate_image(body.image)
    except InputError as e:
        raise HTTPException(status_code=400, detail=str(e))

    model: Classifier = request.app.state.model
    probs = model.predict_proba(image)[0]
    pred = int(probs.argmax())
    conf = float(probs[pred])
    latency_ms = (time.perf_counter() - start) * 1000

    request.app.state.logger.log(
        input_hash=input_hash(image),
        prediction=pred,
        confidence=conf,
        latency_ms=latency_ms,
        mean_pixel=float(image.mean()),
        model_version=model.meta["model_version"],
    )
    return PredictResponse(
        probabilities=[float(p) for p in probs],
        predicted_class=pred,
        label=model.labels[pred],
        confidence=conf,
        model_version=model.meta["model_version"],
    )

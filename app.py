from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI()

model = joblib.load(BASE_DIR / "lr_model.joblib")


class PredictionRequest(BaseModel):
    features: list[float]


class PredictionResponse(BaseModel):
    prediction: float


@app.get("/")
async def read_root():
    html_path = BASE_DIR / "static" / "index.html"

    return HTMLResponse(content=html_path.read_text())


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    try:
        prediction = model.predict([request.features])[0]
        return PredictionResponse(prediction=float(prediction))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    return {"status": "healthy"}

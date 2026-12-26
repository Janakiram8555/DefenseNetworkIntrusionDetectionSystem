import json
from contextlib import asynccontextmanager
from pathlib import Path
import numpy as np
import mlflow.sklearn
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException

from src.schema import (
    IntrusionBatchResponse,
    IntrusionPredictionItem,
    networkFlowInput,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
  cfg = yaml.safe_load(Path("config/config.yaml").read_text())
  m = cfg["model"]
  mlflow.set_tracking_uri(m["tracking_uri"])

  app.state.name, app.state.alias = m["name"], m["alias"]
  app.state.model = mlflow.sklearn.load_model(
      f"models:/{m['name']}@{m['alias']}"
  )
  app.state.cols = (
      cfg["features"]["numeric_cols"] + cfg["features"]["categorical_cols"]
  )
  app.state.threshold = json.loads(Path("artifacts/threshold.json").read_text())[
      "threshold"
  ]
  yield


app = FastAPI(title="Defense Intrusion API", lifespan=lifespan)


@app.get("/health")
def health():
  return {"status": "ok", "threshold": app.state.threshold}


@app.post("/predict", response_model=IntrusionBatchResponse)
def predict(items: list[networkFlowInput]):
  if not items:
    raise HTTPException(400, "Input list cannot be empty.")

  df = pd.DataFrame([i.model_dump() for i in items])[app.state.cols]
  probs = np.asarray(app.state.model.predict_proba(df))[:, 1]
  t = float(app.state.threshold)

  results = [
      IntrusionPredictionItem(
          attack_probability=round(float(p), 4),
          is_intrusion=bool(p >= t),
          threshold_used=t,
      )
      for p in probs
  ]
  return IntrusionBatchResponse(
      model_name=app.state.name,
      alias=app.state.alias,
      count=len(results),
      results=results,
  )
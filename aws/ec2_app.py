import time
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import pandas as pd

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]

app = FastAPI(title="PropVal EC2 Inference Server")

df = fetch_california_housing(as_frame=True).frame
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.06, max_depth=10,
        min_samples_leaf=20, l2_regularization=1.0, random_state=42
    )),
]).fit(df[FEATURES], df["MedHouseVal"])


class HouseFeatures(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(req: HouseFeatures):
    t0 = time.perf_counter()
    row = pd.DataFrame([req.model_dump()])[FEATURES]
    pred = float(model.predict(row)[0])
    inference_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {"prediction": pred, "predictions": [pred], "inference_ms": inference_ms}

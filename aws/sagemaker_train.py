"""SageMaker training + inference script (scikit-learn container).
Training: reads CSVs from SM_CHANNEL_TRAIN, saves model.joblib to SM_MODEL_DIR.
Inference: model_fn / input_fn / predict_fn / output_fn."""
import argparse
import glob
import json
import os

import joblib
import numpy as np
import pandas as pd

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
TARGET = "MedHouseVal"


def train(args):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    files = glob.glob(os.path.join(args.train, "*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.1, random_state=42)

    def make():
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                         ("model", HistGradientBoostingRegressor(max_iter=500, learning_rate=0.06, max_depth=10,
                                                                 min_samples_leaf=20, l2_regularization=1.0,
                                                                 random_state=42))])
    p = make().fit(X_tr, y_tr)
    pred = p.predict(X_va)
    print(f"validation_rmse={np.sqrt(mean_squared_error(y_va, pred)):.4f} validation_r2={r2_score(y_va, pred):.4f}")
    p = make().fit(X, y)  # refit on all data
    joblib.dump(p, os.path.join(args.model_dir, "model.joblib"))


# ---------------- inference handlers ----------------
def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(request_body, content_type="text/csv"):
    if isinstance(request_body, bytes):
        request_body = request_body.decode("utf-8")
    if content_type == "text/csv":
        rows = [[float(v) for v in line.split(",")] for line in request_body.strip().splitlines() if line.strip()]
        return pd.DataFrame(rows, columns=FEATURES)
    if content_type == "application/json":
        data = json.loads(request_body)
        data = data.get("instances", data)
        if isinstance(data, dict):
            data = [data]
        return pd.DataFrame(data)[FEATURES]
    raise ValueError(f"Unsupported content type: {content_type}")


def predict_fn(input_data, model):
    return model.predict(input_data)


def output_fn(prediction, accept="application/json"):
    return json.dumps({"predictions": [float(x) for x in prediction]}), "application/json"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    ap.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    train(ap.parse_args())

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException

from app.schemas import (FEATURE_COLUMNS, BatchRequest, BatchResponse, BatchSummary,
                         HouseFeatures, PredictResponse, ReloadResponse)

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("propval")

_log_lock = threading.Lock()
_model_lock = threading.Lock()


def cfg(name: str, default: str) -> str:
    return os.getenv(name, default)


def load_artifacts():
    model_path, meta_path = Path(cfg("MODEL_PATH", "artifacts/champion/model.joblib")), \
        Path(cfg("METADATA_PATH", "artifacts/champion/metrics.json"))
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Champion artifacts missing: {model_path} / {meta_path}")
    return joblib.load(model_path), json.loads(meta_path.read_text())


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.model, app.state.meta = load_artifacts()
    except Exception as exc:  # fail fast
        log.error("FATAL: cannot load champion artifacts: %s", exc)
        raise
    app.state.started_at = datetime.now(timezone.utc)
    app.state.sm_client = None
    log.info("Loaded champion v%s (mode=%s)", app.state.meta["model_version"], cfg("INFERENCE_MODE", "local"))
    yield


app = FastAPI(title="PropVal Analytics API", version="1.0.0", lifespan=lifespan)


# ---------- helpers ----------
def _sagemaker_predict(df: pd.DataFrame) -> list:
    import boto3
    if app.state.sm_client is None:
        app.state.sm_client = boto3.client("sagemaker-runtime", region_name=cfg("AWS_REGION", "us-east-1"))
    try:
        resp = app.state.sm_client.invoke_endpoint(
            EndpointName=cfg("SAGEMAKER_ENDPOINT_NAME", ""), ContentType="text/csv",
            Accept="application/json", Body=df.to_csv(header=False, index=False))
        return [float(x) for x in json.loads(resp["Body"].read())["predictions"]]
    except Exception as exc:
        log.error("SageMaker invocation failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"SageMaker invocation failed: {exc}")


def infer(df: pd.DataFrame):
    if cfg("INFERENCE_MODE", "local").lower() == "sagemaker":
        return _sagemaker_predict(df), "sagemaker"
    with _model_lock:
        model = app.state.model
    return [float(x) for x in model.predict(df)], "local"


def append_log(entry: dict) -> None:
    path = Path(cfg("PREDICTION_LOG_PATH", "artifacts/prediction_log.jsonl"))
    try:
        with _log_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
    except OSError as exc:
        log.warning("Could not write audit log: %s", exc)


def version() -> str:
    return app.state.meta["model_version"]


# ---------- endpoints ----------
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": app.state.model is not None, "model_version": version()}


@app.post("/predict", response_model=PredictResponse)
def predict(rec: HouseFeatures, bg: BackgroundTasks):
    t0 = time.perf_counter()
    df = pd.DataFrame([rec.model_dump()])[FEATURE_COLUMNS]
    preds, source = infer(df)
    latency = round((time.perf_counter() - t0) * 1000, 2)
    value = round(preds[0], 4)
    bg.add_task(append_log, {"timestamp": datetime.now(timezone.utc).isoformat(), "endpoint": "/predict",
                             "model_version": version(), "latency_ms": latency,
                             "predicted_value": value, "batch_size": 1, "inference_source": source})
    return PredictResponse(predicted_median_value=value, model_version=version(),
                           latency_ms=latency, inference_source=source)


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest, bg: BackgroundTasks):
    t0 = time.perf_counter()
    df = pd.DataFrame([r.model_dump() for r in req.records])[FEATURE_COLUMNS]
    preds, source = infer(df)
    preds = [round(p, 4) for p in preds]
    latency = round((time.perf_counter() - t0) * 1000, 2)
    bg.add_task(append_log, {"timestamp": datetime.now(timezone.utc).isoformat(), "endpoint": "/predict/batch",
                             "model_version": version(), "latency_ms": latency,
                             "batch_size": len(preds), "inference_source": source})
    return BatchResponse(
        predictions=preds,
        summary=BatchSummary(count=len(preds), mean=round(sum(preds) / len(preds), 4),
                             min=min(preds), max=max(preds)),
        model_version=version(), latency_ms=latency, inference_source=source)


@app.get("/model/info")
def model_info():
    m = app.state.meta
    return {"model_version": m["model_version"], "model_family": m.get("model_family"),
            "feature_names": m.get("feature_names", FEATURE_COLUMNS),
            "metrics": {"rmse": m.get("rmse"), "mae": m.get("mae"), "r2": m.get("r2")},
            "promoted_at": m.get("promoted_at") or m.get("trained_at")}


@app.get("/stats")
def stats():
    total, lat_sum, lat_n = 0, 0.0, 0
    path = Path(cfg("PREDICTION_LOG_PATH", "artifacts/prediction_log.jsonl"))
    started = app.state.started_at.isoformat()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("timestamp", "") >= started:
                total += int(e.get("batch_size", 1))
                lat_sum += float(e.get("latency_ms", 0))
                lat_n += 1
    bpath = Path(cfg("BATCH_STATS_PATH", "artifacts/batch_stats.json"))
    batch = json.loads(bpath.read_text()) if bpath.exists() else None
    return {"serving": {"total_predictions_since_startup": total,
                        "mean_latency_ms": round(lat_sum / lat_n, 2) if lat_n else 0.0,
                        "started_at": started},
            "airflow_batch_summary": batch}


@app.post("/model/reload", response_model=ReloadResponse)
def reload_model():
    previous = version()
    try:
        model, meta = load_artifacts()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reload failed, keeping v{previous}: {exc}")
    with _model_lock:
        app.state.model, app.state.meta = model, meta
    log.info("Reloaded model v%s -> v%s", previous, meta["model_version"])
    return ReloadResponse(status="reloaded", previous_version=previous, new_version=meta["model_version"])

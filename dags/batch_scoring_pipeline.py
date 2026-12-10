"""DAG 2 - Batch inference every 6 hours + monitoring summary consumed by FastAPI /stats."""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import pandas as pd
from airflow.sdk import dag, get_current_context, task

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
ART = BASE / "artifacts"
CHAMP = ART / "champion"
TMP = ART / "tmp"


@dag(
    dag_id="batch_scoring_pipeline",
    schedule="0 */6 * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=30)},
    tags=["propval", "batch"],
)
def batch_scoring_pipeline():
    @task
    def check_inputs_and_model() -> dict:
        from include.ml.preprocess import validate_dataframe
        model_p, meta_p, data_p = CHAMP / "model.joblib", CHAMP / "metrics.json", DATA / "incoming_scoring.csv"
        for p in (model_p, meta_p, data_p):
            if not p.exists():
                raise FileNotFoundError(f"Required input missing: {p}")
        meta = json.loads(meta_p.read_text())
        for key in ("model_version", "r2", "rmse", "mae"):
            if key not in meta:
                raise ValueError(f"metrics.json missing key '{key}'")
        validate_dataframe(pd.read_csv(data_p), require_target=False)
        print(f"Pre-flight OK. Champion v{meta['model_version']}")
        return {"model_version": meta["model_version"]}

    @task
    def run_batch_inference(check: dict) -> dict:
        from include.ml.preprocess import FEATURE_COLUMNS
        model = joblib.load(CHAMP / "model.joblib")
        df = pd.read_csv(DATA / "incoming_scoring.csv")
        preds = model.predict(df[FEATURE_COLUMNS])
        TMP.mkdir(parents=True, exist_ok=True)
        out = TMP / "batch_inference.csv"
        df.assign(predicted_median_value=preds).to_csv(out, index=False)
        return {"tmp_path": str(out), "model_version": check["model_version"], "rows": int(len(df))}

    @task
    def save_batch_predictions(info: dict) -> str:
        run_id = re.sub(r"[^A-Za-z0-9_.-]", "_", get_current_context()["run_id"])
        out = ART / "predictions" / f"batch_{run_id}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(info["tmp_path"])
        df.insert(0, "scored_at", datetime.now(timezone.utc).isoformat())
        df.to_csv(out, index=False)
        print(f"Saved {len(df)} predictions to {out}")
        return str(out)

    @task
    def compute_monitoring_stats(info: dict) -> dict:
        p = pd.read_csv(info["tmp_path"])["predicted_median_value"]
        stats = {
            "record_count": int(len(p)),
            "mean_prediction": round(float(p.mean()), 4),
            "min_prediction": round(float(p.min()), 4),
            "max_prediction": round(float(p.max()), 4),
            "extreme_prediction_count": int(((p < 0.5) | (p > 5.0)).sum()),
            "model_version": info["model_version"],
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        (ART / "batch_stats.json").write_text(json.dumps(stats, indent=2))
        print(stats)
        return stats

    inf = run_batch_inference(check_inputs_and_model())
    [save_batch_predictions(inf), compute_monitoring_stats(inf)]  # fan-out


batch_scoring_pipeline()

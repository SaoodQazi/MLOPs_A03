"""DAG 1 - Daily retraining + champion-vs-challenger promotion (TaskFlow API)."""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from airflow.sdk import TriggerRule, dag, task

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
ART = BASE / "artifacts"
CHAMP = ART / "champion"
TMP = ART / "tmp"

MIN_R2 = 0.78
MIN_DELTA = 0.005


def _decide(evals: dict, champion_metrics: dict) -> dict:
    best = max(evals.values(), key=lambda m: m["r2"])
    delta = round(best["r2"] - champion_metrics["r2"], 4)
    ok = best["r2"] >= MIN_R2 and delta >= MIN_DELTA
    if ok:
        reason = f"{best['model_family']} R2={best['r2']} (>= {MIN_R2}) and dR2={delta} (>= {MIN_DELTA})"
    else:
        reason = (f"Best challenger {best['model_family']} R2={best['r2']}, dR2={delta}; "
                  f"needs R2 >= {MIN_R2} and dR2 >= {MIN_DELTA}")
    return {"promote": ok, "best": best, "delta_r2": delta, "reason": reason}


@dag(
    dag_id="retrain_and_promote_pipeline",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=30)},
    tags=["propval", "retrain"],
)
def retrain_and_promote_pipeline():
    @task
    def ingest_and_validate() -> dict:
        from include.ml.preprocess import validate_dataframe

        base = pd.read_csv(DATA / "baseline_train.csv")
        new = pd.read_csv(DATA / "new_batch.csv")
        df = pd.concat([base, new], ignore_index=True)
        validate_dataframe(df, require_target=True)  # columns, nulls, dtypes, ranges
        TMP.mkdir(parents=True, exist_ok=True)
        out = TMP / "combined_train.csv"
        df.to_csv(out, index=False)
        return {"train_path": str(out), "rows": int(len(df))}

    @task
    def train_model_a(ingest: dict) -> str:
        from include.ml.train import train_model
        out = TMP / "model_a_random_forest.joblib"
        train_model(ingest["train_path"], out, "random_forest", random_state=42)
        return str(out)

    @task
    def train_model_b(ingest: dict) -> str:
        from include.ml.train import train_model
        out = TMP / "model_b_hist_gb.joblib"
        train_model(ingest["train_path"], out, "hist_gb", random_state=42)
        return str(out)

    @task
    def evaluate_candidates(path_a: str, path_b: str) -> dict:
        from include.ml.evaluate import evaluate_model
        eval_path = DATA / "eval_holdout.csv"
        out = {}
        for key, path, family in (("model_a", path_a, "RandomForestRegressor"),
                                  ("model_b", path_b, "HistGradientBoostingRegressor")):
            m = evaluate_model(path, eval_path, TMP / f"{key}_metrics.json",
                               model_version="candidate", model_family=family)
            out[key] = {"model_family": family, "model_path": path, "rmse": m["rmse"],
                        "mae": m["mae"], "r2": m["r2"], "eval_rows": m["eval_rows"]}
        return out  # lightweight dict only

    @task.branch
    def choose_champion_or_challenger(evals: dict) -> str:
        champ = json.loads((CHAMP / "metrics.json").read_text())
        d = _decide(evals, champ)
        print(f"Champion v{champ['model_version']} R2={champ['r2']} | {d['reason']}")
        return "promote_challenger" if d["promote"] else "keep_current_champion"

    @task
    def promote_challenger(evals: dict) -> dict:
        champ = json.loads((CHAMP / "metrics.json").read_text())
        d = _decide(evals, champ)
        best = d["best"]
        old = champ["model_version"]
        archive = ART / "archive" / f"v{old}"
        archive.mkdir(parents=True, exist_ok=True)
        shutil.copytree(CHAMP, archive, dirs_exist_ok=True)

        new_version = f"{int(old.split('.')[0]) + 1}.0.0"
        shutil.copy2(best["model_path"], CHAMP / "model.joblib")
        now = datetime.now(timezone.utc).isoformat()
        from include.ml.preprocess import FEATURE_COLUMNS
        meta = {
            "model_version": new_version,
            "model_family": best["model_family"],
            "feature_names": FEATURE_COLUMNS,
            "eval_rows": best["eval_rows"],
            "rmse": best["rmse"], "mae": best["mae"], "r2": best["r2"],
            "random_state": 42,
            "trained_at": now, "promoted_at": now,
            "previous_version": old, "delta_r2": d["delta_r2"],
        }
        (CHAMP / "metrics.json").write_text(json.dumps(meta, indent=2))
        print(f"PROMOTED {best['model_family']}: v{old} -> v{new_version}; archived to {archive}")
        return {"promoted": True, "new_version": new_version, "old_version": old}

    @task
    def keep_current_champion(evals: dict) -> dict:
        champ = json.loads((CHAMP / "metrics.json").read_text())
        d = _decide(evals, champ)
        print(f"KEEPING champion v{champ['model_version']} (R2={champ['r2']}). Reason: {d['reason']}")
        return {"promoted": False, "reason": d["reason"]}

    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary(evals: dict) -> None:
        champ = json.loads((CHAMP / "metrics.json").read_text())
        print("=== Pipeline summary ===")
        for k, v in evals.items():
            print(f"{k}: {v['model_family']} RMSE={v['rmse']} MAE={v['mae']} R2={v['r2']}")
        print(f"Active champion: v{champ['model_version']} ({champ['model_family']}) R2={champ['r2']}")

    ing = ingest_and_validate()
    a, b = train_model_a(ing), train_model_b(ing)  # parallel
    evals = evaluate_candidates(a, b)
    route = choose_champion_or_challenger(evals)
    promote, keep = promote_challenger(evals), keep_current_champion(evals)
    route >> [promote, keep]
    [promote, keep] >> log_pipeline_summary(evals)


retrain_and_promote_pipeline()

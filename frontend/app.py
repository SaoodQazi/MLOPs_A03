import os

import httpx
import streamlit as st

API = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
st.set_page_config(page_title="PropVal Analytics", page_icon="🏠", layout="wide")
st.title("🏠 PropVal Analytics - Valuation Card")
st.caption(f"Backend: {API}")


def call(method: str, path: str, **kw):
    try:
        return httpx.request(method, f"{API}{path}", timeout=15, **kw)
    except httpx.HTTPError as exc:
        st.error(f"Cannot reach API: {exc}")
        return None


left, right = st.columns(2)
with left:
    st.subheader("Predict")
    d = {"MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.984127, "AveBedrms": 1.02381,
         "Population": 322.0, "AveOccup": 2.555556, "Latitude": 37.88, "Longitude": -122.23}
    payload = {k: st.number_input(k, value=v, format="%.6f") for k, v in d.items()}  # no bounds: API validates
    if st.button("Predict", type="primary"):
        r = call("POST", "/predict", json=payload)
        if r is not None and r.status_code == 200:
            j = r.json()
            st.metric("Predicted median value ($100k)", j["predicted_median_value"])
            st.write(f"Model version: **{j['model_version']}** | Latency: **{j['latency_ms']} ms** | "
                     f"Source: **{j['inference_source']}**")
        elif r is not None:
            st.error(f"API returned {r.status_code}")
            if r.status_code == 422:
                for e in r.json().get("detail", []):
                    st.warning(f"{'.'.join(map(str, e['loc'][1:]))}: {e['msg']}")
            else:
                st.code(r.text)

with right:
    st.subheader("Model & Batch Stats")
    info, stats = call("GET", "/model/info"), call("GET", "/stats")
    if info is not None and info.status_code == 200:
        i = info.json()
        st.write(f"**{i['model_family']}** v{i['model_version']} - promoted {i['promoted_at']}")
        c1, c2, c3 = st.columns(3)
        c1.metric("RMSE", i["metrics"]["rmse"]); c2.metric("MAE", i["metrics"]["mae"]); c3.metric("R²", i["metrics"]["r2"])
    if stats is not None and stats.status_code == 200:
        s = stats.json()
        a, b = st.columns(2)
        a.metric("Predictions served", s["serving"]["total_predictions_since_startup"])
        b.metric("Mean latency (ms)", s["serving"]["mean_latency_ms"])
        st.markdown("**Latest Airflow batch summary**")
        st.json(s["airflow_batch_summary"] or {"info": "No batch run yet"})
    st.button("Refresh stats")
    st.divider()
    if st.button("Reload Champion Model"):
        r = call("POST", "/model/reload")
        if r is not None and r.status_code == 200:
            j = r.json()
            st.success(f"{j['status']}: {j['previous_version']} -> {j['new_version']}")
        elif r is not None:
            st.error(f"{r.status_code}: {r.text}")

"""Lambda Function URL proxy -> EC2 FastAPI /predict. Env var: EC2_API_URL (e.g. http://1.2.3.4:8000)"""
import base64
import json
import os
import time
import urllib.error
import urllib.request

REQUIRED = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]


def _resp(code, body):
    return {"statusCode": code, "headers": {"Content-Type": "application/json"}, "body": json.dumps(body)}


def lambda_handler(event, context):
    raw = event.get("body") or ""
    if event.get("isBase64Encoded"):
        raw = base64.b64decode(raw).decode("utf-8")
    try:
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("body must be a JSON object")
    except (ValueError, TypeError) as exc:
        print(f"status=400 reason=invalid_json {exc}")
        return _resp(400, {"error": f"Invalid JSON body: {exc}"})

    missing = [k for k in REQUIRED if k not in payload]
    if missing:
        print(f"status=400 missing={missing}")
        return _resp(400, {"error": f"Missing required feature keys: {missing}"})

    base = os.environ.get("EC2_API_URL", "").rstrip("/")
    if not base:
        return _resp(500, {"error": "EC2_API_URL is not configured"})

    req = urllib.request.Request(f"{base}/predict", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            status, data = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        status, data = e.code, {"error": "upstream error", "detail": e.read().decode(errors="replace")}
    except Exception as e:
        print(f"status=502 upstream_unreachable {e}")
        return _resp(502, {"error": f"Upstream unreachable: {e}"})
    latency = round((time.perf_counter() - t0) * 1000, 2)
    print(f"status={status} roundtrip_latency_ms={latency}")
    return _resp(status, {"upstream_status": status, "proxy_latency_ms": latency, "upstream_response": data})

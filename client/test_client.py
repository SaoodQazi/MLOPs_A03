"""Automated endpoint verification. Usage: python client/test_client.py [--base-url URL]"""
import argparse
import sys
import time

import httpx

VALID = [
    {"MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.984127, "AveBedrms": 1.02381,
     "Population": 322.0, "AveOccup": 2.555556, "Latitude": 37.88, "Longitude": -122.23},
    {"MedInc": 3.5, "HouseAge": 25.0, "AveRooms": 5.2, "AveBedrms": 1.1,
     "Population": 1200.0, "AveOccup": 3.0, "Latitude": 34.05, "Longitude": -118.25},
    {"MedInc": 2.1, "HouseAge": 10.0, "AveRooms": 4.0, "AveBedrms": 1.0,
     "Population": 800.0, "AveOccup": 2.8, "Latitude": 36.7, "Longitude": -119.8},
]
INVALID = {**VALID[0], "MedInc": -1.0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    base = ap.parse_args().base_url.rstrip("/")
    results = []
    with httpx.Client(timeout=60) as c:
        def check(name, method, path, expected, validator=None, **kw):
            t0 = time.perf_counter()
            try:
                r = c.request(method, base + path, **kw)
                ms = (time.perf_counter() - t0) * 1000
                ok = r.status_code == expected
                if ok and validator:
                    ok = bool(validator(r.json()))
                results.append((name, method, path, expected, r.status_code, ms, ok))
            except Exception as exc:
                results.append((name, method, path, expected, f"ERR {type(exc).__name__}", 0.0, False))

        check("health", "GET", "/health", 200, lambda j: j["status"] == "ok" and j["model_loaded"])
        check("model info", "GET", "/model/info", 200, lambda j: {"model_version", "metrics", "feature_names"} <= j.keys())
        for i, p in enumerate(VALID, 1):
            check(f"predict valid #{i}", "POST", "/predict", 200,
                  lambda j: "predicted_median_value" in j and "inference_source" in j, json=p)
        check("predict invalid (MedInc<=0)", "POST", "/predict", 422, json=INVALID)
        check("predict batch (3)", "POST", "/predict/batch", 200,
              lambda j: j["summary"]["count"] == 3, json={"records": VALID})
        time.sleep(0.5)  # let background audit log flush
        check("stats", "GET", "/stats", 200, lambda j: "serving" in j and "airflow_batch_summary" in j)
        check("model reload", "POST", "/model/reload", 200, lambda j: "previous_version" in j and "new_version" in j)

    print(f"\nTarget: {base}\n{'TEST':32}{'ENDPOINT':16}{'EXP':>5}{'GOT':>6}{'MS':>10}  RESULT")
    for name, m, path, exp, got, ms, ok in results:
        print(f"{name:32}{m + ' ' + path:16}{exp:>5}{str(got):>6}{ms:>10.1f}  {'PASS' if ok else 'FAIL'}")
    passed = sum(r[-1] for r in results)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

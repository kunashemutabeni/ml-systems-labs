# Load test: start the service, run Locust at concurrency 1, 10, 50, 100, collect p50/p95/p99.
# Client-side latency comes from Locust (includes HTTP + JSON); server-side latency comes
# from the request log (time inside /predict only). Both are compared with Lab 9 offline numbers.
#   python lab10/src/loadtest.py

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

LAB = Path(__file__).resolve().parent.parent
ROOT = LAB.parent
RESULTS = LAB / "results"
LOG = LAB / "logs" / "loadtest_requests.jsonl"
HOST = "http://127.0.0.1:8000"
USERS = [1, 10, 50, 100]
DURATION = os.environ.get("LOADTEST_DURATION", "30s")
BIN = Path(sys.executable).parent


def wait_healthy(timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        try:
            if requests.get(HOST + "/health", timeout=1).json()["model_loaded"]:
                return
        except requests.RequestException:
            pass
        time.sleep(0.3)
    raise RuntimeError("service did not start")


def line_count(path):
    return sum(1 for _ in path.open()) if path.exists() else 0


def main():
    RESULTS.mkdir(exist_ok=True)
    LOG.parent.mkdir(exist_ok=True)
    LOG.unlink(missing_ok=True)  # this script's own output from a previous run
    server = subprocess.Popen(
        [BIN / "uvicorn", "service.main:app", "--app-dir", str(LAB / "src"),
         "--port", "8000", "--log-level", "warning"],
        env={**os.environ, "LOG_PATH": str(LOG)},
    )
    rows = []
    try:
        wait_healthy()
        for users in USERS:
            start_line = line_count(LOG)
            prefix = RESULTS / f"locust_u{users}"
            subprocess.run(
                [BIN / "locust", "-f", str(LAB / "src" / "locustfile.py"), "--headless",
                 "-u", str(users), "-r", str(users), "-t", DURATION, "--host", HOST,
                 "--csv", str(prefix), "--only-summary", "--loglevel", "WARNING"],
                check=True,
            )
            agg = pd.read_csv(f"{prefix}_stats.csv").query("Name == 'Aggregated'").iloc[0]
            with LOG.open() as f:
                server_ms = np.array([json.loads(l)["latency_ms"] for i, l in enumerate(f) if i >= start_line])
            rows.append({
                "users": users,
                "requests": int(agg["Request Count"]),
                "failures": int(agg["Failure Count"]),
                "throughput_rps": float(agg["Requests/s"]),
                "client_p50_ms": float(agg["50%"]),
                "client_p95_ms": float(agg["95%"]),
                "client_p99_ms": float(agg["99%"]),
                "server_p50_ms": float(np.percentile(server_ms, 50)),
                "server_p95_ms": float(np.percentile(server_ms, 95)),
                "server_p99_ms": float(np.percentile(server_ms, 99)),
            })
            print(rows[-1])
            time.sleep(2)
    finally:
        server.terminate()
        server.wait()

    df = pd.DataFrame(rows)
    offline = pd.read_csv(ROOT / "lab09" / "results" / "offline_latency.csv").set_index("runtime").loc["onnxruntime"]
    df["offline_p50_ms"] = offline["p50_ms"]
    df["offline_p95_ms"] = offline["p95_ms"]
    df["offline_p99_ms"] = offline["p99_ms"]
    df.to_csv(RESULTS / "load_test.csv", index=False, float_format="%.3f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

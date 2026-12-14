# Drift check: compare the mean pixel of recent requests with the training reference.
# Alert if KS p-value < 0.01 or PSI > 0.2.
#   python lab10/src/drift.py --log lab10/logs/requests.jsonl --window 500

import argparse
import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

LAB = Path(__file__).resolve().parent.parent
REFERENCE = LAB / "fixtures" / "reference_means.npy"
P_THRESHOLD = 0.01
PSI_THRESHOLD = 0.2


def recent_values(log_path, window, field="mean_pixel"):
    with Path(log_path).open() as f:
        last = deque(f, maxlen=window)
    return np.array([json.loads(line)[field] for line in last if line.strip()], dtype=np.float64)


def psi(reference, current, bins=10, eps=1e-4):
    # bin edges = deciles of the reference, so each reference bin holds ~10%
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def check_drift(current, reference):
    ks = ks_2samp(reference, current)
    value = psi(reference, current)
    reasons = []
    if ks.pvalue < P_THRESHOLD:
        reasons.append(f"KS p={ks.pvalue:.2e} < {P_THRESHOLD}")
    if value > PSI_THRESHOLD:
        reasons.append(f"PSI={value:.3f} > {PSI_THRESHOLD}")
    return {
        "n_recent": int(len(current)),
        "recent_mean": float(np.mean(current)),
        "reference_mean": float(np.mean(reference)),
        "ks_stat": float(ks.statistic),
        "ks_p_value": float(ks.pvalue),
        "psi": value,
        "alert": bool(reasons),
        "reasons": reasons,
    }


def run(log_path, window=500, alerts_path=None, day=None, reference_path=REFERENCE):
    result = check_drift(recent_values(log_path, window), np.load(reference_path))
    result = {"checked_at": datetime.now(timezone.utc).isoformat(), "day": day, **result}
    if alerts_path:
        Path(alerts_path).parent.mkdir(parents=True, exist_ok=True)
        with Path(alerts_path).open("a") as f:
            f.write(json.dumps(result) + "\n")
    status = "DRIFT ALERT" if result["alert"] else "ok"
    print(f"[{status}] day={day} n={result['n_recent']} mean={result['recent_mean']:.3f} "
          f"(ref {result['reference_mean']:.3f}) KS p={result['ks_p_value']:.2e} PSI={result['psi']:.3f} "
          + "; ".join(result["reasons"]))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=LAB / "logs" / "requests.jsonl")
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--alerts", default=LAB / "logs" / "drift_alerts.jsonl")
    ap.add_argument("--day", default=datetime.now(timezone.utc).date().isoformat())
    a = ap.parse_args()
    run(a.log, a.window, a.alerts, a.day)

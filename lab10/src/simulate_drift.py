# Drift demonstration over 4 simulated days, 500 requests per day, through the real API.
#   day 1: normal test images                      -> expect no alert
#   day 2-4: same images made brighter (+0.3, clip) -> expect drift alert every day
# After each day: drift check (KS + PSI) and retraining policy check.
# Writes logs/requests.jsonl, logs/drift_alerts.jsonl and results/drift_demo.csv.
#   python lab10/src/simulate_drift.py

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "src"))
LOG = LAB / "logs" / "requests.jsonl"
ALERTS = LAB / "logs" / "drift_alerts.jsonl"
os.environ["LOG_PATH"] = str(LOG)

from fastapi.testclient import TestClient  # noqa: E402

import drift  # noqa: E402
import policy  # noqa: E402
from service.main import app  # noqa: E402

PER_DAY = 500
SHIFT = 0.3
DAYS = [("2026-12-13", 0.0), ("2026-12-14", SHIFT), ("2026-12-15", SHIFT), ("2026-12-16", SHIFT)]


def main():
    # start from empty logs so the evidence only holds this demo
    for p in (LOG, ALERTS):
        p.unlink(missing_ok=True)
    data = np.load(LAB / "fixtures" / "test_1000.npz")
    images, labels = data["images"].astype(np.float32) / 255.0, data["labels"]
    rng = np.random.default_rng(42)
    baseline_acc = None
    rows = []

    with TestClient(app) as client:
        for day, shift in DAYS:
            idx = rng.choice(len(images), PER_DAY, replace=False)
            batch = np.clip(images[idx] + shift, 0.0, 1.0)
            correct = 0
            for img, y in zip(batch, labels[idx]):
                r = client.post("/predict", json={"image": img.tolist()})
                r.raise_for_status()
                correct += r.json()["predicted_class"] == y
            acc = correct / PER_DAY
            baseline_acc = acc if baseline_acc is None else baseline_acc

            result = drift.run(LOG, window=PER_DAY, alerts_path=ALERTS, day=day)
            retrain, reasons = policy.should_retrain(policy.daily_alerts(ALERTS), baseline_acc, acc)
            print(f"           accuracy that day {acc:.3f} | retrain: {retrain} {reasons}")
            rows.append({
                "day": day, "shift": shift, "requests": PER_DAY,
                "mean_pixel": result["recent_mean"], "ks_p_value": result["ks_p_value"],
                "psi": result["psi"], "drift_alert": result["alert"],
                "accuracy": acc, "retrain_triggered": retrain, "retrain_reasons": "; ".join(reasons),
            })

    out = pd.DataFrame(rows)
    out.to_csv(LAB / "results" / "drift_demo.csv", index=False, float_format="%.4g")


if __name__ == "__main__":
    main()

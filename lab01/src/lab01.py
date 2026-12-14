# Lab 1: train two models, then measure how fast, big and memory-hungry they are

import os
import random
import statistics
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from memory_profiler import memory_usage
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Results go in lab01/results
RESULTS = Path(__file__).resolve().parent.parent / "results"

# Limits for each device: memory (MB), time per prediction (ms), file size (KB)
LIMITS = {
    "Cloud": {"memory_mb": float("inf"), "latency_ms": 100, "size_kb": 500 * 1024},
    "Edge": {"memory_mb": 1024, "latency_ms": 50, "size_kb": 50 * 1024},
    "Mobile": {"memory_mb": 256, "latency_ms": 20, "size_kb": 10 * 1024},
    "TinyML": {"memory_mb": 256 / 1024, "latency_ms": 10, "size_kb": 100},
}


def set_seeds():
    # Same random numbers every run
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


def median_time(func, repeats):
    # Run once to warm up, then time it several times and keep the middle value
    func()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        func()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def memory_added_mb(func):
    # Extra memory used while func runs
    samples = memory_usage((func, (), {}), interval=0.01)
    return max(samples) - samples[0]


def check_fit(row):
    # For each device: "yes", or what is too big or too slow
    result = {"model": row["model"]}
    for device, limit in LIMITS.items():
        problems = []
        if row["memory_mb"] > limit["memory_mb"]:
            problems.append("memory")
        if row["latency_ms"] > limit["latency_ms"]:
            problems.append("speed")
        if row["size_kb"] > limit["size_kb"]:
            problems.append("size")
        result[device] = "yes" if not problems else "no (" + ", ".join(problems) + ")"
    return result


def main():
    set_seeds()
    RESULTS.mkdir(parents=True, exist_ok=True)

    # Hide a harmless warning: Logistic Regression stops at 1000 steps
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    # Load the data and keep 30% aside for testing
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    one_tumour = X_test[:1]
    rows = []

    for name, model in models.items():
        # Memory: measure the first training run (later runs reuse memory and look free)
        memory_mb = memory_added_mb(lambda: model.fit(X_train, y_train))

        # Accuracy on the test data
        accuracy = accuracy_score(y_test, model.predict(X_test))

        # Time to train, and time to predict one tumour
        train_s = median_time(lambda: model.fit(X_train, y_train), repeats=5)
        latency_ms = median_time(lambda: model.predict(one_tumour), repeats=100) * 1000

        # File size
        model_path = RESULTS / "model.joblib"
        joblib.dump(model, model_path)
        size_bytes = os.path.getsize(model_path)

        rows.append({
            "model": name,
            "accuracy": accuracy,
            "train_time_s": train_s,
            "latency_ms": latency_ms,
            "size_bytes": size_bytes,
            "size_kb": size_bytes / 1024,
            "memory_mb": memory_mb,
        })

    results = pd.DataFrame(rows)
    results[["model", "accuracy"]].to_csv(
        RESULTS / "baseline_accuracy.csv", index=False, float_format="%.4f"
    )
    results.to_csv(RESULTS / "measurements.csv", index=False, float_format="%.4f")

    # Which devices each model fits
    fit = pd.DataFrame([check_fit(row) for _, row in results.iterrows()])
    fit.to_csv(RESULTS / "deployment_fit.csv", index=False)

    print(results.to_string(index=False), end="\n\n")
    print(fit.to_string(index=False))


if __name__ == "__main__":
    main()

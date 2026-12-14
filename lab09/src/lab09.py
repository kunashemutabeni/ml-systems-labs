# Lab 9 (short version): offline single-sample latency of the Fashion-MNIST CNN.
# Protocol: warm-up 10, repetitions 100, seed 42, laptop plugged in, other apps closed.
# Repeated 5 times per runtime so run-to-run variation can be seen.
# Gives the offline numbers Lab 10 compares the online (HTTP) latency with.

import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from torchvision import datasets, transforms

LAB = Path(__file__).resolve().parent.parent
ROOT = LAB.parent
RESULTS = LAB / "results"
sys.path.insert(0, str(ROOT / "lab03" / "src"))
from models import CNN  # noqa: E402

WARMUP, REPS, RUNS = 10, 100, 5


def set_seeds():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


def one_image():
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    test = datasets.FashionMNIST(ROOT / "data", train=False, download=True, transform=tf)
    return test[0][0].unsqueeze(0)


def measure(fn):
    # first call ever = cold start, then warm-up, then timed repetitions
    t = time.perf_counter()
    fn()
    cold = (time.perf_counter() - t) * 1000
    runs = []
    for _ in range(RUNS):
        for _ in range(WARMUP):
            fn()
        times = []
        for _ in range(REPS):
            t = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t) * 1000)
        runs.append(times)
    return cold, runs


def main():
    set_seeds()
    RESULTS.mkdir(parents=True, exist_ok=True)
    x = one_image()

    model = CNN()
    model.load_state_dict(torch.load(ROOT / "lab03" / "results" / "cnn.pt"))
    model.eval()
    sess = ort.InferenceSession(str(ROOT / "lab08" / "results" / "cnn.onnx"), providers=["CPUExecutionProvider"])
    xn = x.numpy()

    def torch_call():
        with torch.no_grad():
            model(x)

    runtimes = {"pytorch": torch_call, "onnxruntime": lambda: sess.run(None, {"input": xn})}

    rows, all_times = [], {}
    for name, fn in runtimes.items():
        cold, runs = measure(fn)
        flat = np.concatenate(runs)
        all_times[name] = flat
        per_run_p50 = [np.percentile(r, 50) for r in runs]
        rows.append({
            "runtime": name,
            "cold_start_ms": cold,
            "p50_ms": np.percentile(flat, 50),
            "p95_ms": np.percentile(flat, 95),
            "p99_ms": np.percentile(flat, 99),
            "p50_min_over_runs_ms": min(per_run_p50),
            "p50_max_over_runs_ms": max(per_run_p50),
            "samples": len(flat),
        })
        print(f"{name:12s} cold {cold:.2f} ms | p50 {rows[-1]['p50_ms']:.3f} p95 {rows[-1]['p95_ms']:.3f} "
              f"p99 {rows[-1]['p99_ms']:.3f} ms | run p50 range {min(per_run_p50):.3f}-{max(per_run_p50):.3f}")

    pd.DataFrame(rows).to_csv(RESULTS / "offline_latency.csv", index=False, float_format="%.4f")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, t in all_times.items():
        ax.hist(t, bins=60, alpha=0.6, label=name)
    ax.set_xlabel("Single-sample latency (ms)")
    ax.set_ylabel("Count")
    ax.set_title(f"Offline latency, {RUNS} runs x {REPS} reps after {WARMUP} warm-up")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "latency_hist.png", dpi=150)


if __name__ == "__main__":
    main()

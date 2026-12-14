# Lab 9 (short version)

## Goal

Measure offline single-sample latency of the Fashion-MNIST CNN under a fixed protocol, for PyTorch and ONNX Runtime. These are the offline numbers Lab 10 compares with.

**Not done here:** batch-size throughput (step 3), thread scaling (step 4), the roofline experiment (step 5) and CodeCarbon (step 6).

## Protocol (written before measuring)

- Workload: single-sample inference (batch 1) of the Lab 3 Fashion-MNIST CNN on one fixed test image.
- Metric: latency percentiles p50, p95, p99 in ms.
- Warm-up 10, repetitions 100, seed 42. The whole thing repeated 5 times per runtime (500 samples) to see run-to-run variation.
- The very first call is timed on its own as the cold start.
- Timer: `time.perf_counter()`. CPU only (Apple M2, 8 cores), default threads.
- Conditions: laptop plugged in, other apps closed.
- Code: `src/lab09.py`. Results: `results/offline_latency.csv`, `results/latency_hist.png`.

## Results

| Runtime | Cold start (ms) | p50 (ms) | p95 (ms) | p99 (ms) | p50 range over 5 runs (ms) |
|---|---|---|---|---|---|
| PyTorch | 1.10 | 0.088 | 0.187 | 0.291 | 0.086 – 0.117 |
| ONNX Runtime | 0.11 | 0.026 | 0.051 | 0.074 | 0.026 – 0.027 |

## Conclusions

1. **Cold start:** the first PyTorch call took about 12× longer than a warm call. That is why the warm-up runs are needed.
2. **ONNX Runtime vs PyTorch:** ONNX Runtime's p50 is about 3.4× lower. Its slowest run (0.027 ms) is still far below PyTorch's fastest run (0.086 ms), so the difference is much bigger than the run-to-run variation.
3. **Tail latency:** p99 is 3× p50 for both runtimes, so there is a long tail even on an idle laptop.

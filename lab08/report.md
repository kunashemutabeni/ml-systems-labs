# Lab 8 (short version)

## Goal

Quantize and export the Lab 3 Fashion-MNIST CNN, check the ONNX export is correct, and pick the model to deploy in Lab 10.

**Not done here:** manual tensor quantization (step 1), the pruned/distilled combinations (step 5) and the project milestone (step 6). I only did what Lab 10 needs.

## Method

- Model: the Lab 3 CNN (`lab03/results/cnn.pt`, 20,490 parameters).
- Quantization backend: `qnnpack`, because this is an Apple M2 (Apple Silicon).
- Dynamic quantization: `quantize_dynamic` on the `Linear` layer (int8).
- Static quantization: fused conv+ReLU, `get_default_qconfig("qnnpack")`, calibrated on 500 random training images (seed 42), then converted to int8.
- ONNX: `torch.onnx.export` (opset 17, dynamic batch). Compared outputs with PyTorch on 1024 test images, then ran it in ONNX Runtime.
- Accuracy is on the full 10k test set. Latency is single-sample: 10 warm-up runs, then the median and p95 of 100 runs.
- Code: `src/lab08.py`. Results: `results/variants.csv`, `results/onnx_check.csv`.

## Results

| Variant | Test accuracy | Size (KB) | p50 latency (ms) | p95 latency (ms) |
|---|---|---|---|---|
| Baseline FP32 (PyTorch) | 0.8865 | 82.7 | 0.086 | 0.273 |
| Dynamic quant int8 | 0.8860 | 37.5 | 0.183 | 0.341 |
| Static quant int8 | 0.8847 | 25.4 | 0.254 | 0.282 |
| ONNX FP32 (ONNX Runtime) | 0.8865 | 81.4 | 0.028 | 0.064 |

ONNX check: the largest absolute difference from PyTorch was **2.5e-5**, below the 1e-4 tolerance. **Passed.**

## Conclusions

1. Quantization made the model 2–3× smaller and lost very little accuracy (at most 0.2 points). On this CPU, though, both int8 versions were **slower** than FP32. The model is tiny, so the extra quantize/dequantize steps cost more than the int8 maths saves.
2. ONNX Runtime gave the same accuracy as PyTorch and was about 3× faster for one image.
3. **Deployed model for Lab 10:** the ONNX FP32 model. It is the most accurate and the fastest, and 81 KB is not a problem on a server. It also means the Lab 10 service doesn't need PyTorch, only `onnxruntime`.

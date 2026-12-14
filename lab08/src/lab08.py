# Lab 8 (short version): quantize and export the Lab 3 Fashion-MNIST CNN.
# Only the parts Lab 10 needs: FP32 baseline, dynamic quant, static quant, ONNX export.
# Pruned / distilled variants are not done here.

import os
import platform
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from torch import nn
from torch.ao import quantization as tq
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

LAB = Path(__file__).resolve().parent.parent
ROOT = LAB.parent
RESULTS = LAB / "results"
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "lab03" / "src"))
from models import CNN  # noqa: E402

MEAN, STD = 0.2860, 0.3530
# Apple Silicon -> qnnpack, Intel/AMD -> fbgemm
BACKEND = "qnnpack" if platform.machine() == "arm64" else "fbgemm"


def set_seeds():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


def loaders():
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])
    train = datasets.FashionMNIST(DATA, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(DATA, train=False, download=True, transform=tf)
    calib_idx = torch.randperm(len(train), generator=torch.Generator().manual_seed(42))[:500]
    calib = DataLoader(Subset(train, calib_idx.tolist()), batch_size=100)
    return calib, DataLoader(test, batch_size=256)


def load_fp32():
    m = CNN()
    m.load_state_dict(torch.load(ROOT / "lab03" / "results" / "cnn.pt"))
    return m.eval()


def accuracy(predict, loader):
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (predict(x).argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


def latency_ms(predict, x, warmup=10, reps=100):
    with torch.no_grad():
        for _ in range(warmup):
            predict(x)
        times = []
        for _ in range(reps):
            t = time.perf_counter()
            predict(x)
            times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times), float(np.percentile(times, 95))


def size_kb(model):
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        torch.save(model.state_dict(), f.name)
        kb = os.path.getsize(f.name) / 1024
    os.remove(f.name)
    return kb


def static_quant(fp32, calib):
    m = load_fp32()
    # net = conv,relu,pool,conv,relu,pool,flatten,linear -> fuse conv+relu pairs
    tq.fuse_modules(m.net, [["0", "1"], ["3", "4"]], inplace=True)
    q = tq.QuantWrapper(m).eval()
    q.qconfig = tq.get_default_qconfig(BACKEND)
    tq.prepare(q, inplace=True)
    with torch.no_grad():
        for x, _ in calib:  # 500 random training images
            q(x)
    tq.convert(q, inplace=True)
    return q


def export_onnx(model, test_loader):
    path = RESULTS / "cnn.onnx"
    dummy = torch.randn(1, 1, 28, 28)
    torch.onnx.export(
        model, dummy, path, input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17,
    )
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    with torch.no_grad():
        for i, (x, _) in enumerate(test_loader):
            ref = model(x).numpy()
            out = sess.run(None, {"input": x.numpy()})[0]
            max_diff = max(max_diff, float(np.abs(ref - out).max()))
            if i == 3:  # first 1024 test images is enough to check
                break

    def predict(x):
        return torch.from_numpy(sess.run(None, {"input": x.numpy()})[0])

    return path, sess, predict, max_diff


def main():
    set_seeds()
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.backends.quantized.engine = BACKEND
    print("Quantization backend:", BACKEND, "| threads:", torch.get_num_threads())
    calib, test = loaders()
    x1 = next(iter(test))[0][:1]

    fp32 = load_fp32()
    dyn = tq.quantize_dynamic(load_fp32(), {nn.Linear}, dtype=torch.qint8)
    stat = static_quant(fp32, calib)
    onnx_path, _, onnx_predict, max_diff = export_onnx(fp32, test)
    print(f"ONNX max |diff| vs PyTorch: {max_diff:.2e} (pass if < 1e-4: {max_diff < 1e-4})")

    variants = [
        ("baseline_fp32", fp32, size_kb(fp32)),
        ("dynamic_quant_int8", dyn, size_kb(dyn)),
        ("static_quant_int8", stat, size_kb(stat)),
        ("onnx_fp32_ort", onnx_predict, os.path.getsize(onnx_path) / 1024),
    ]
    rows = []
    for name, predict, kb in variants:
        acc = accuracy(predict, test)
        p50, p95 = latency_ms(predict, x1)
        rows.append({"variant": name, "test_acc": acc, "size_kb": kb, "latency_p50_ms": p50, "latency_p95_ms": p95})
        print(f"{name:20s} acc {acc:.4f}  size {kb:7.1f} KB  p50 {p50:.3f} ms  p95 {p95:.3f} ms")

    df = pd.DataFrame(rows)
    df["backend"] = BACKEND
    df.to_csv(RESULTS / "variants.csv", index=False, float_format="%.4f")
    pd.DataFrame([{"onnx_max_abs_diff": max_diff, "tolerance": 1e-4, "passed": max_diff < 1e-4}]).to_csv(
        RESULTS / "onnx_check.csv", index=False)


if __name__ == "__main__":
    main()

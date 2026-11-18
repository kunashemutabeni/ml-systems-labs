# Lab 3: build an MLP, a CNN and a small Transformer, then compare their size,
# FLOPs, speed and accuracy on Fashion-MNIST

import random
import statistics
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from thop import profile
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchinfo import summary
from torchvision import datasets, transforms

from models import MODELS

LAB = Path(__file__).resolve().parent.parent
RESULTS = LAB / "results"
DATA = LAB.parent / "data"

BATCH = 128
EPOCHS = 5
LR = 1e-3


def set_seeds():
    # Same random numbers every run
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


def load_data():
    # Official 60k train split into 55k train + 5k validation; official 10k test
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    full = datasets.FashionMNIST(DATA, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(DATA, train=False, download=True, transform=tf)
    train, val = random_split(full, [55_000, 5_000], generator=torch.Generator().manual_seed(42))
    return (
        DataLoader(train, batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(42)),
        DataLoader(val, batch_size=BATCH),
        DataLoader(test, batch_size=BATCH),
    )


# ---------- FLOPs by hand (Ch. 4 formulas; 1 multiply-add = 2 FLOPs; biases, ReLU,
# pooling, softmax and LayerNorm are left out) ----------

def linear_flops(n_in, n_out, rows=1):
    return 2 * n_in * n_out * rows


def conv_flops(k, c_in, c_out, h_out, w_out):
    return 2 * k * k * c_in * c_out * h_out * w_out


def encoder_layer_flops(seq=16, d=64, ff=128):
    parts = {
        "QKV projections": 2 * seq * d * 3 * d,
        "attention scores (QK^T)": 2 * seq * seq * d,
        "weighted sum (scores x V)": 2 * seq * seq * d,
        "output projection": 2 * seq * d * d,
        "feed-forward (2 linears)": 2 * seq * d * ff * 2,
    }
    return parts, sum(parts.values())


def hand_model_flops():
    _, layer = encoder_layer_flops()
    return {
        "MLP": linear_flops(784, 256) + linear_flops(256, 128) + linear_flops(128, 10),
        "CNN": conv_flops(3, 1, 16, 28, 28) + conv_flops(3, 16, 32, 14, 14) + linear_flops(32 * 7 * 7, 10),
        "Attention": linear_flops(49, 64, rows=16) + 2 * layer + linear_flops(64, 10),
    }


def thop_flops(module, x):
    # thop reports multiply-adds (MACs); x2 to get FLOPs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        macs, _ = profile(module, inputs=(x,), verbose=False)
    # thop leaves counters on the modules; remove them so they do not end up in saved weights
    for m in module.modules():
        for name in ("total_ops", "total_params"):
            if name in m._buffers:
                del m._buffers[name]
    return 2 * macs


def layer_comparison():
    # One layer of each type: hand formula vs thop
    enc = nn.TransformerEncoderLayer(64, 4, 128, batch_first=True).eval()
    parts, enc_hand = encoder_layer_flops()
    rows = [
        ("Linear 784->256 (MLP layer 1)", linear_flops(784, 256),
         thop_flops(nn.Linear(784, 256), torch.randn(1, 784))),
        ("Conv2d 16->32, 3x3, out 14x14 (CNN layer 2)", conv_flops(3, 16, 32, 14, 14),
         thop_flops(nn.Conv2d(16, 32, 3, padding=1), torch.randn(1, 16, 14, 14))),
        ("Transformer encoder layer (seq 16, d 64, ff 128)", enc_hand,
         thop_flops(enc, torch.randn(1, 16, 64))),
    ]
    df = pd.DataFrame(rows, columns=["layer", "hand_flops", "thop_flops"])
    df["thop_over_hand"] = df["thop_flops"] / df["hand_flops"]
    parts_df = pd.DataFrame(list(parts.items()), columns=["part", "hand_flops"])
    return df, parts_df


# ---------- speed ----------

def median_ms(model, x, repeats, warmup=10):
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - start)
    return statistics.median(times) * 1000


# ---------- training ----------

def accuracy(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


def train(model, train_dl, val_dl):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        start = time.perf_counter()
        total_loss = n = 0
        for x, y in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(y)
            n += len(y)
        seconds = time.perf_counter() - start
        val_acc = accuracy(model, val_dl)
        history.append({"epoch": epoch, "train_loss": total_loss / n, "val_acc": val_acc, "epoch_s": seconds})
        print(f"  epoch {epoch}: loss {total_loss / n:.4f}, val acc {val_acc:.4f}, {seconds:.1f} s")
    return history


def plot(results):
    colours = {"MLP": "#4C72B0", "CNN": "#DD8452", "Attention": "#55A868"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    panels = [
        ("params", "Parameters", True),
        ("latency_b1_ms", "Latency, batch 1 (ms)", False),
        ("latency_b128_ms", "Latency, batch 128 (ms)", False),
    ]
    for ax, (col, label, logx) in zip(axes, panels):
        for _, r in results.iterrows():
            ax.scatter(r[col], r["test_acc"], s=90, color=colours[r["model"]], zorder=3)
            ax.annotate(r["model"], (r[col], r["test_acc"]), textcoords="offset points", xytext=(8, -4))
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel("Test accuracy")
        ax.grid(alpha=0.3)
    fig.suptitle("Fashion-MNIST: accuracy vs cost (5 epochs, Adam 1e-3)")
    fig.tight_layout()
    fig.savefig(RESULTS / "tradeoffs.png", dpi=150)


def main():
    set_seeds()
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(torch.get_num_threads())  # use the default, recorded below
    print("Threads:", torch.get_num_threads(), "| device: CPU")

    train_dl, val_dl, test_dl = load_data()

    # Hand vs thop for one layer of each type
    layers, enc_parts = layer_comparison()
    layers.to_csv(RESULTS / "layer_flops.csv", index=False, float_format="%.3f")
    enc_parts.to_csv(RESULTS / "encoder_layer_flops_breakdown.csv", index=False)
    print(layers.to_string(index=False), end="\n\n")

    hand = hand_model_flops()
    rows, histories = [], []
    summaries = []
    for name, cls in MODELS.items():
        print(f"== {name} ==")
        set_seeds()
        model = cls()

        info = summary(model, input_size=(1, 1, 28, 28), verbose=0)
        summaries.append(f"===== {name} =====\n{info}\n")
        params = info.total_params

        model.eval()
        flops_thop = thop_flops(model, torch.randn(1, 1, 28, 28))
        lat1 = median_ms(model, torch.randn(1, 1, 28, 28), repeats=100)
        lat128 = median_ms(model, torch.randn(128, 1, 28, 28), repeats=20)

        hist = train(model, train_dl, val_dl)
        for h in hist:
            histories.append({"model": name, **h})
        test_acc = accuracy(model, test_dl)
        torch.save(model.state_dict(), RESULTS / f"{name.lower()}.pt")
        print(f"  test acc {test_acc:.4f}")

        rows.append({
            "model": name,
            "params": params,
            "hand_flops": hand[name],
            "thop_flops": flops_thop,
            "latency_b1_ms": lat1,
            "latency_b128_ms": lat128,
            "per_image_b128_ms": lat128 / 128,
            "train_s_per_epoch": statistics.mean(h["epoch_s"] for h in hist),
            "val_acc": hist[-1]["val_acc"],
            "test_acc": test_acc,
        })

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS / "results.csv", index=False, float_format="%.4f")
    pd.DataFrame(histories).to_csv(RESULTS / "training_history.csv", index=False, float_format="%.4f")
    (RESULTS / "torchinfo_summaries.txt").write_text("\n".join(summaries))
    plot(results)
    print()
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()

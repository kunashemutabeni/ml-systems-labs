import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train import LAB, MODELS, build_datasets, build_optimizer, load_config, seed_everything

WORKERS = [0, 1, 2, 4, 8]
ROUNDS = 3
STEPS = 150
BATCH = 128


def timed(ds, n, work):
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=n)
    t0 = time.perf_counter()
    it = iter(dl)
    x, y = next(it)
    t1 = time.perf_counter()
    for _ in range(STEPS):
        x, y = next(it)
        work(x, y)
    t2 = time.perf_counter()
    del it
    return t1 - t0, STEPS * BATCH / (t2 - t1)


def step(model, opt, x, y):
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)


def compute_only(model, opt, batches):
    start = time.perf_counter()
    for x, y in batches:
        step(model, opt, x, y)
    return len(batches) * BATCH / (time.perf_counter() - start)




def main():
    cfg = load_config(LAB / "configs" / "base.yaml")
    seed_everything(cfg["seed"])
    train_ds, _, _ = build_datasets(cfg)
    model = MODELS["CNN"]()
    opt = build_optimizer(cfg, model)
    batches = [next(iter(DataLoader(train_ds, batch_size=BATCH, shuffle=True)))] * STEPS
    compute_only(model, opt, batches[:20])

    res = {n: {"startup": [], "loader": [], "full": []} for n in WORKERS}
    ceiling = []
    for r in range(ROUNDS):
        ceiling.append(compute_only(model, opt, batches))
        for n in WORKERS:
            startup, rate = timed(train_ds, n, lambda x, y: None)
            res[n]["startup"].append(startup)
            res[n]["loader"].append(rate)
            res[n]["full"].append(timed(train_ds, n, lambda x, y: step(model, opt, x, y))[1])
            print(f"round {r + 1} workers {n}: startup {startup:.2f}s, loader {rate:.0f}/s, "
                  f"train {res[n]['full'][-1]:.0f}/s", flush=True)

    comp = statistics.median(ceiling)
    df = pd.DataFrame([{
        "num_workers": n,
        "startup_s": statistics.median(res[n]["startup"]),
        "loader_only_samples_s": statistics.median(res[n]["loader"]),
        "compute_only_samples_s": comp,
        "training_samples_s": statistics.median(res[n]["full"]),
        "training_min": min(res[n]["full"]), "training_max": max(res[n]["full"]),
    } for n in WORKERS])
    df["est_epoch_s"] = df["startup_s"] + 55000 / df["training_samples_s"]
    df["bottleneck"] = ["data loading" if l < comp else "compute"
                        for l in df["loader_only_samples_s"]]
    out = LAB / "results"
    df.to_csv(out / "tables" / "workers_bench.csv", index=False, float_format="%.1f")
    print(df.to_string(index=False))

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    x = [str(n) for n in WORKERS]
    ax.plot(x, df["loader_only_samples_s"], "s--", label="data loader alone")
    ax.axhline(comp, color="grey", ls=":", label="compute alone (data already in memory)")
    ax.errorbar(x, df["training_samples_s"],
                yerr=[df["training_samples_s"] - df["training_min"], df["training_max"] - df["training_samples_s"]],
                fmt="o-", capsize=4, label="full training step, steady state (median, min-max of 3)")
    ax.set_yscale("log")
    ax.set(xlabel="num_workers", ylabel="samples / s (log scale)",
           title=f"num_workers: steady-state throughput (startup excluded)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax2.bar(x, 55000 / df["training_samples_s"], label="steady-state training")
    ax2.bar(x, df["startup_s"], bottom=55000 / df["training_samples_s"], label="worker start-up")
    ax2.set(xlabel="num_workers", ylabel="seconds", title="Estimated time for one 55k-sample epoch")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "plots" / "workers_bench.png", dpi=150)


if __name__ == "__main__":
    main()

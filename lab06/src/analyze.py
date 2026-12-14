import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd

from train import LAB, RUNS

OUT = LAB / "results"
TABLES = OUT / "tables"
PLOTS = OUT / "plots"


def hist(name):
    return pd.read_csv(RUNS / name / "history.csv")


def summ(name):
    return json.loads((RUNS / name / "summary.json").read_text())


def save(df, name):
    df.to_csv(TABLES / f"{name}.csv", index=False, float_format="%.4f")
    print(f"\n== {name} ==\n{df.to_string(index=False)}")


def workers():
    rows = []
    for n in [0, 1, 2, 4, 8]:
        h = hist(f"workers_{n}")
        rows.append({"num_workers": n, "epoch_s": h["epoch_s"].median(),
                     "data_wait_s": h["data_s"].median(), "compute_s": h["compute_s"].median(),
                     "throughput": h["throughput"].median()})
    df = pd.DataFrame(rows)
    save(df, "workers")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    x = [str(n) for n in df["num_workers"]]
    ax[0].bar(x, df["compute_s"], label="forward + backward + step", color="#4C72B0")
    ax[0].bar(x, df["data_wait_s"], bottom=df["compute_s"], label="waiting for data", color="#DD8452")
    ax[0].set(xlabel="num_workers", ylabel="seconds per epoch (median of 3)", title="Where the epoch goes")
    ax[0].legend()
    ax[1].plot(x, df["throughput"], marker="o")
    ax[1].set(xlabel="num_workers", ylabel="samples / s", title="Training throughput")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS / "workers.png", dpi=150)


def batch():
    rows = []
    for b in [32, 64, 128, 256, 512]:
        h, s = hist(f"batch_{b}"), summ(f"batch_{b}")
        rows.append({"batch_size": b, "steps_per_epoch": -(-55000 // b),
                     "throughput": h["throughput"].median(), "epoch_s": h["epoch_s"].median(),
                     "peak_rss_mb": s["rss_peak_mb"], "rss_increase_mb": s["rss_increase_mb"],
                     "val_acc": s["final_val_acc"], "test_acc": s["test_acc"]})
    df = pd.DataFrame(rows)
    save(df, "batch")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    x = [str(b) for b in df["batch_size"]]
    for a, col, label in zip(ax, ["throughput", "rss_increase_mb", "test_acc"],
                             ["samples / s", "extra memory during training (MB)", "test accuracy after 5 epochs"]):
        a.plot(x, df[col], marker="o")
        a.set(xlabel="batch size", ylabel=label)
        a.grid(alpha=0.3)
    fig.suptitle("Batch-size study (Adam 1e-3, 5 epochs)")
    fig.tight_layout()
    fig.savefig(PLOTS / "batch.png", dpi=150)


def sched():
    runs = [f"{o}_{s}" for o in ["sgd", "adam"] for s in ["step", "cosine", "plateau"]]
    rows = []
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for r in runs:
        h, s = hist(r), summ(r)
        rows.append({"run": r, "optimizer": r.split("_")[0], "scheduler": r.split("_")[1],
                     "final_train_loss": h["train_loss"].iloc[-1], "final_val_loss": h["val_loss"].iloc[-1],
                     "best_val_acc": s["best_val_acc"], "final_val_acc": s["final_val_acc"],
                     "test_acc": s["test_acc"], "final_lr": h["lr"].iloc[-1]})
        style = "-" if r.startswith("adam") else "--"
        ax[0].plot(h["epoch"], h["val_acc"], style, marker=".", label=r)
        ax[1].plot(h["epoch"], h["train_loss"], style, marker=".", label=r)
        ax[2].plot(h["epoch"], h["lr"] / h["lr"].iloc[0], style, marker=".", label=r)
    ax[0].set(ylabel="validation accuracy")
    ax[1].set(ylabel="training loss")
    ax[2].set(ylabel="learning rate / starting lr")
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle("Schedules and optimizers, 10 epochs each (SGD lr 0.05 momentum 0.9, Adam lr 1e-3)")
    fig.tight_layout()
    fig.savefig(PLOTS / "schedules.png", dpi=150)
    save(pd.DataFrame(rows), "schedules")


def compare(a, b, title, fname, mark=None):
    ha, hb = hist(a), hist(b)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for h, name, style in [(ha, a, "-o"), (hb, b, "--x")]:
        ax[0].plot(h["epoch"], h["train_loss"], style, label=name)
        ax[1].plot(h["epoch"], h["val_loss"], style, label=name)
        ax[2].plot(h["epoch"], h["val_acc"], style, label=name)
    for a_, lab in zip(ax, ["training loss", "validation loss", "validation accuracy"]):
        a_.set(xlabel="epoch", ylabel=lab)
        a_.grid(alpha=0.3)
        if mark:
            a_.axvline(mark + 0.5, color="grey", ls=":", label="interrupted / resumed")
    ax[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(PLOTS / fname, dpi=150)

    m = ha.merge(hb, on="epoch", suffixes=("_a", "_b"))
    df = pd.DataFrame({"epoch": m["epoch"],
                       f"train_loss_{a}": m["train_loss_a"], f"train_loss_{b}": m["train_loss_b"],
                       f"val_acc_{a}": m["val_acc_a"], f"val_acc_{b}": m["val_acc_b"],
                       "abs_diff_train_loss": (m["train_loss_a"] - m["train_loss_b"]).abs(),
                       "abs_diff_val_acc": (m["val_acc_a"] - m["val_acc_b"]).abs(),
                       f"epoch_s_{a}": m["epoch_s_a"], f"epoch_s_{b}": m["epoch_s_b"]})
    return df


def accum():
    df = compare("accum_bs256", "accum_bs64x4",
                 "Batch 256 vs batch 64 x 4 accumulation steps (Adam 1e-3, 10 epochs)", "accumulation.png")
    save(df, "accumulation")
    s = pd.DataFrame([{"run": r, **{k: summ(r)[k] for k in
                                    ["test_acc", "throughput_mean", "rss_increase_mb"]}}
                      for r in ["accum_bs256", "accum_bs64x4"]])
    save(s, "accumulation_summary")


def resume():
    df = compare("resume_full", "resume_interrupted",
                 "Uninterrupted vs interrupted after epoch 3 and resumed (Adam + cosine, 10 epochs)",
                 "resume.png", mark=3)
    save(df, "resume")


def mlflow_runs():
    mlflow.set_tracking_uri((LAB.parent / "mlruns").as_uri())
    runs = mlflow.search_runs(experiment_names=["lab06"])
    cols = ["tags.mlflow.runName", "run_id", "status", "start_time", "params.train.batch_size",
            "params.train.accum_steps", "params.data.num_workers", "params.optimizer.name",
            "params.optimizer.lr", "params.scheduler.name", "params.train.epochs",
            "metrics.val_acc", "metrics.test_acc", "metrics.throughput_mean", "metrics.rss_increase_mb"]
    runs = runs[[c for c in cols if c in runs]].sort_values("start_time")
    runs.columns = [c.split(".", 1)[-1] if c.startswith(("params.", "metrics.")) else c for c in runs.columns]
    runs.to_csv(TABLES / "mlflow_runs.csv", index=False)
    print(f"\n{len(runs)} MLflow runs exported")


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    for f in [batch, sched, accum, resume, mlflow_runs]:
        f()


if __name__ == "__main__":
    main()

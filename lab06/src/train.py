
import argparse
import copy
import json
import math
import random
import sys
import threading
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, RandomSampler, Subset
from torchvision import datasets, transforms

SRC = Path(__file__).resolve().parent
LAB = SRC.parent
RUNS = LAB / "results" / "runs"


sys.path.insert(0, str(LAB.parent / "lab03" / "src"))
from models import MODELS  # noqa: E402



def load_config(path, overrides=()):
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, last = key.split(".")
        for p in parents:
            node = node[p]
        node[last] = yaml.safe_load(value)
    return cfg


def resolve(path):
    return (SRC / path).resolve()


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out



def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)



def build_datasets(cfg):
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    root = resolve(cfg["data"]["root"])
    full = datasets.FashionMNIST(root, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(root, train=False, download=True, transform=tf)
    perm = torch.randperm(len(full), generator=torch.Generator().manual_seed(cfg["seed"])).tolist()
    n_val = cfg["data"]["val_size"]
    return Subset(full, perm[n_val:]), Subset(full, perm[:n_val]), test


def build_loaders(cfg, train_ds, val_ds, test_ds):
    d, t = cfg["data"], cfg["train"]
    sampler_gen = torch.Generator()
    common = dict(num_workers=d["num_workers"], worker_init_fn=seed_worker,
                  persistent_workers=d["persistent_workers"] and d["num_workers"] > 0)
    train_dl = DataLoader(train_ds, batch_size=t["batch_size"],
                          sampler=RandomSampler(train_ds, generator=sampler_gen), **common)
    val_dl = DataLoader(val_ds, batch_size=512, num_workers=0)
    test_dl = DataLoader(test_ds, batch_size=512, num_workers=0)
    return train_dl, val_dl, test_dl, sampler_gen


def build_optimizer(cfg, model):
    o = cfg["optimizer"]
    if o["name"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    if o["name"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=o["lr"], momentum=o["momentum"],
                               weight_decay=o["weight_decay"])
    raise ValueError(o["name"])


def build_scheduler(cfg, opt):
    s, epochs = cfg["scheduler"], cfg["train"]["epochs"]
    if s["name"] == "none":
        return None
    if s["name"] == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=s["step_size"], gamma=s["gamma"])
    if s["name"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    if s["name"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=s["factor"],
                                                          patience=s["patience"])
    raise ValueError(s["name"])



class PeakMemory:
    def __init__(self):
        self.proc = psutil.Process()
        self.peak = 0
        self._stop = threading.Event()

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.005)

    def __enter__(self):
        self.baseline = self.proc.memory_info().rss
        self.peak = self.baseline
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.thread.join()



def train_one_epoch(model, loader, opt, accum, device, n_samples):
    model.train()
    bs = loader.batch_size
    n_batches = math.ceil(n_samples / bs)
    total_loss = correct = seen = 0
    data_s = compute_s = 0.0
    opt.zero_grad(set_to_none=True)

    t0 = time.perf_counter()
    it = iter(loader)
    for i in range(n_batches):
        x, y = next(it)
        x, y = x.to(device), y.to(device)
        t1 = time.perf_counter()
        data_s += t1 - t0

        first = (i // accum) * accum
        last = min(first + accum, n_batches) - 1
        group_n = min(n_samples, (last + 1) * bs) - first * bs

        out = model(x)
        loss_sum = F.cross_entropy(out, y, reduction="sum")
        (loss_sum / group_n).backward()
        if i == last:
            opt.step()
            opt.zero_grad(set_to_none=True)

        total_loss += loss_sum.item()
        correct += (out.argmax(1) == y).sum().item()
        seen += len(y)
        t0 = time.perf_counter()
        compute_s += t0 - t1

    return {"train_loss": total_loss / seen, "train_acc": correct / seen,
            "data_s": data_s, "compute_s": compute_s, "samples": seen}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = correct = seen = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total_loss += F.cross_entropy(out, y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item()
        seen += len(y)
    return total_loss / seen, correct / seen


def save_checkpoint(path, **state):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state()}


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])


# ---------------------------------------------------------------- main

def run(cfg):
    name = cfg["run_name"]
    t = cfg["train"]
    device = torch.device(t["device"])
    run_dir = RUNS / name
    ckpt_dir = resolve(cfg["checkpoint"]["dir"]) / name
    run_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(cfg["seed"])
    train_ds, val_ds, test_ds = build_datasets(cfg)
    train_dl, val_dl, test_dl, sampler_gen = build_loaders(cfg, train_ds, val_ds, test_ds)
    model = MODELS[cfg["model"]["name"]]().to(device)
    opt = build_optimizer(cfg, model)
    sched = build_scheduler(cfg, opt)

    start_epoch, history, best_val, run_id = 1, [], -1.0, None
    if t["resume"]:
        ckpt = torch.load(resolve(t["resume"]), weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        if sched is not None:
            sched.load_state_dict(ckpt["scheduler"])
        set_rng_state(ckpt["rng"])
        start_epoch = ckpt["epoch"] + 1
        history, best_val, run_id = ckpt["history"], ckpt["best_val"], ckpt["mlflow_run_id"]
        print(f"[{name}] resumed from {t['resume']} at epoch {start_epoch}")

    mlflow.set_tracking_uri(resolve(cfg["mlflow"]["tracking_uri"]).as_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    with mlflow.start_run(run_id=run_id, run_name=None if run_id else name) as active:
        if run_id is None:
            mlflow.log_params(flatten(cfg))
            mlflow.log_param("model.params", sum(p.numel() for p in model.parameters()))
            mlflow.log_param("torch.threads", torch.get_num_threads())
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        mlflow.log_artifact(str(run_dir / "config.yaml"))

        stopped = False
        with PeakMemory() as mem:
            for epoch in range(start_epoch, t["epochs"] + 1):
                sampler_gen.manual_seed(cfg["seed"] + epoch)
                lr = opt.param_groups[0]["lr"]
                tr = train_one_epoch(model, train_dl, opt, t["accum_steps"], device, len(train_ds))
                val_loss, val_acc = evaluate(model, val_dl, device)
                if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    sched.step(val_loss)
                elif sched is not None:
                    sched.step()

                epoch_s = tr["data_s"] + tr["compute_s"]
                row = {"epoch": epoch, "lr": lr, "train_loss": tr["train_loss"],
                       "train_acc": tr["train_acc"], "val_loss": val_loss, "val_acc": val_acc,
                       "epoch_s": epoch_s, "data_s": tr["data_s"], "compute_s": tr["compute_s"],
                       "throughput": tr["samples"] / epoch_s}
                history.append(row)
                mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
                print(f"[{name}] epoch {epoch}: loss {tr['train_loss']:.4f} val_acc {val_acc:.4f} "
                      f"lr {lr:.2e} {epoch_s:.1f}s (data {tr['data_s']:.1f}s) "
                      f"{row['throughput']:.0f} samples/s")

                state = dict(model=model.state_dict(), optimizer=opt.state_dict(),
                             scheduler=sched.state_dict() if sched else None, epoch=epoch,
                             rng=rng_state(), history=history, best_val=max(best_val, val_acc),
                             mlflow_run_id=active.info.run_id, config=cfg)
                save_checkpoint(ckpt_dir / "last.pt", **state)
                if val_acc > best_val:
                    best_val = val_acc
                    save_checkpoint(ckpt_dir / "best.pt", **state)

                if t["stop_after_epoch"] is not None and epoch >= t["stop_after_epoch"]:
                    stopped = True
                    print(f"[{name}] simulated interruption after epoch {epoch}")
                    break

        hist_df = pd.DataFrame(history)
        hist_df.to_csv(run_dir / "history.csv", index=False, float_format="%.6f")
        mlflow.log_artifact(str(run_dir / "history.csv"))

        summary = {"run_name": name, "stopped_early": stopped,
                   "epochs_done": int(hist_df["epoch"].max()),
                   "final_val_acc": float(hist_df["val_acc"].iloc[-1]),
                   "best_val_acc": float(best_val),
                   "throughput_mean": float(hist_df["throughput"].mean()),
                   "epoch_s_mean": float(hist_df["epoch_s"].mean()),
                   "data_s_mean": float(hist_df["data_s"].mean()),
                   "compute_s_mean": float(hist_df["compute_s"].mean()),
                   "rss_baseline_mb": mem.baseline / 2**20,
                   "rss_peak_mb": mem.peak / 2**20,
                   "rss_increase_mb": (mem.peak - mem.baseline) / 2**20}
        if not stopped:
            _, test_acc = evaluate(model, test_dl, device)
            summary["test_acc"] = test_acc
            mlflow.log_metric("test_acc", test_acc)
            mlflow.log_artifact(str(ckpt_dir / "best.pt"), artifact_path="checkpoints")
        mlflow.log_metrics({k: v for k, v in summary.items()
                            if isinstance(v, float) and k != "test_acc"})
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        mlflow.log_artifact(str(run_dir / "summary.json"))
        if stopped:
            mlflow.end_run(status="KILLED")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(LAB / "configs" / "base.yaml"))
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args()
    cfg = load_config(args.config, args.set)
    print(json.dumps(run(copy.deepcopy(cfg)), indent=2))


if __name__ == "__main__":
    main()

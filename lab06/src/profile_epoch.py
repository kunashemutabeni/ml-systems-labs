import argparse
import time

import pandas as pd
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function

from train import (LAB, MODELS, build_datasets, build_loaders, build_optimizer, load_config,
                   seed_everything)

PHASES = ["data_loading", "forward", "backward", "optimizer_step"]
OUT = LAB / "results" / "profile"


def one_epoch(model, loader, opt, n_batches, labelled):
    model.train()
    it = iter(loader)
    for _ in range(n_batches):
        with record_function("data_loading") if labelled else _null():
            x, y = next(it)
        with record_function("forward") if labelled else _null():
            loss = F.cross_entropy(model(x), y)
        with record_function("backward") if labelled else _null():
            loss.backward()
        with record_function("optimizer_step") if labelled else _null():
            opt.step()
            opt.zero_grad(set_to_none=True)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(LAB / "configs" / "base.yaml"))
    p.add_argument("--set", action="append", default=[])
    args = p.parse_args()
    cfg = load_config(args.config, args.set)
    OUT.mkdir(parents=True, exist_ok=True)

    seed_everything(cfg["seed"])
    train_ds, val_ds, test_ds = build_datasets(cfg)
    loader, *_ , gen = build_loaders(cfg, train_ds, val_ds, test_ds)
    gen.manual_seed(cfg["seed"])
    model = MODELS[cfg["model"]["name"]]()
    opt = build_optimizer(cfg, model)
    n_batches = len(loader)

    one_epoch(model, loader, opt, 20, labelled=False)

    start = time.perf_counter()
    one_epoch(model, loader, opt, n_batches, labelled=False)
    unprofiled = time.perf_counter() - start

    with profile(activities=[ProfilerActivity.CPU]) as prof:
        start = time.perf_counter()
        one_epoch(model, loader, opt, n_batches, labelled=True)
        wall = time.perf_counter() - start

    events = {e.key: e for e in prof.key_averages()}
    rows = [{"phase": ph, "time_s": events[ph].cpu_time_total / 1e6} for ph in PHASES]
    df = pd.DataFrame(rows)
    df.loc[len(df)] = {"phase": "other (loop, profiler overhead)", "time_s": wall - df["time_s"].sum()}
    df["share_%"] = 100 * df["time_s"] / wall
    df.to_csv(OUT / "profile_breakdown.csv", index=False, float_format="%.3f")

    table = prof.key_averages().table(sort_by="cpu_time_total", row_limit=30)
    (OUT / "profiler_top_ops.txt").write_text(
        f"One epoch, {n_batches} batches of {cfg['train']['batch_size']}, "
        f"num_workers={cfg['data']['num_workers']}, profiled wall {wall:.2f} s, "
        f"same epoch without profiler {unprofiled:.2f} s\n\n{table}\n")
    print(table)
    print(f"profiled wall {wall:.2f} s, unprofiled {unprofiled:.2f} s")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

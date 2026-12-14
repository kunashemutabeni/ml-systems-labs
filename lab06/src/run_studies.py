import argparse
import json
import subprocess
import sys

from train import LAB, RUNS

SRC = LAB / "src"
CKPT = "../results/checkpoints"


def studies(workers):
    w = f"data.num_workers={workers}"
    pw = "data.persistent_workers=true"
    return {
        "workers": [
            (f"workers_{n}", ["train.epochs=3", f"data.num_workers={n}"]) for n in [0, 1, 2, 4, 8]
        ],
        "batch": [
            (f"batch_{b}", ["train.epochs=5", f"train.batch_size={b}", w, pw]) for b in [32, 64, 128, 256, 512]
        ],
        "sched": [
            (f"{o}_{s}", ["train.epochs=10", f"optimizer.name={o}", f"optimizer.lr={lr}",
                          f"scheduler.name={s}", w])
            for o, lr in [("sgd", 0.05), ("adam", 0.001)] for s in ["step", "cosine", "plateau"]
        ],
        "accum": [
            ("accum_bs256", ["train.epochs=10", "train.batch_size=256", "train.accum_steps=1", w, pw]),
            ("accum_bs64x4", ["train.epochs=10", "train.batch_size=64", "train.accum_steps=4", w, pw]),
        ],
        "resume": [
            ("resume_full", ["train.epochs=10", "scheduler.name=cosine", w]),
            ("resume_interrupted", ["train.epochs=10", "scheduler.name=cosine", w,
                                    "train.stop_after_epoch=3"]),
            ("resume_interrupted", ["train.epochs=10", "scheduler.name=cosine", w,
                                    f"train.resume={CKPT}/resume_interrupted/last.pt"]),
        ],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("study", nargs="+", choices=["workers", "batch", "sched", "accum", "resume"])
    p.add_argument("--workers", type=int, default=0, help="num_workers for every study but 'workers'")
    args = p.parse_args()
    for name in args.study:
        for run_name, sets in studies(args.workers)[name]:
            cmd = [sys.executable, "train.py", "--set", f"run_name={run_name}"]
            for s in sets:
                cmd += ["--set", s]
            print(">>", " ".join(cmd[1:]), flush=True)
            subprocess.run(cmd, cwd=SRC, check=True)
            print(json.loads((RUNS / run_name / "summary.json").read_text()), flush=True)


if __name__ == "__main__":
    main()

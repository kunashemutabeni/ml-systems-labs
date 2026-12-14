# Lab 6: Training pipelines and project proposal

## Goal

Turn the Lab 3 training code into a reproducible, config-driven pipeline with experiment tracking and checkpoints. Then use it to find where training time goes and how worker count, batch size, optimizer, schedule, gradient accumulation and resuming affect speed, memory and accuracy.

## Method

- **Model:** the best Lab 3 model, the **CNN** (20,490 parameters, 88.65% test accuracy in Lab 3), imported from `lab03/src/models.py`. Same data split as Lab 3: Fashion-MNIST 55k train / 5k validation (seed 42) / 10k test.
- **Computer:** Apple M2 (4 performance + 4 efficiency cores), 16 GB, CPU only, 8 PyTorch threads. Other apps (Teams, Chrome) were running, which makes single timings noisy (see the note under Task 3).
- **Code** (`src/`):
  - `train.py`: the pipeline (Task 1).
  - `profile_epoch.py`: Task 2.
  - `workers_bench.py`: Task 3.
  - `run_studies.py`: runs every other study as separate `train.py` runs.
  - `analyze.py`: builds the tables and plots in `results/`.
- **Reproduce:**
  ```bash
  cd lab06/src
  python profile_epoch.py
  python workers_bench.py
  python run_studies.py batch sched accum resume --workers 1
  python analyze.py
  ```
  The MLflow runs can be browsed with `mlflow ui --backend-store-uri mlruns`, run from the repo root.

## Task 1: YAML-driven pipeline

Everything a run needs is in one YAML file, `configs/base.yaml`: seed, data, model, epochs, batch size, accumulation, optimizer, scheduler, checkpoint folder and MLflow experiment. Each study run is that file plus a few `--set key=value` overrides, e.g. `--set train.batch_size=256`.

| Feature | How |
|---|---|
| **Seed** | Python, NumPy and PyTorch are seeded. Each DataLoader worker gets its own seed. The shuffle order comes from its own generator, re-seeded with `seed + epoch` every epoch, so epoch *k* sees the same order whether or not training was interrupted. |
| **Checkpoints** | Every epoch saves `last.pt`: model, optimizer, scheduler, epoch, all random-number states, history, and the MLflow run ID. The best validation epoch is also saved as `best.pt`. Files are written to a temporary file and then renamed, so a crash during saving never leaves a broken checkpoint. |
| **Resume** | `train.resume=<path>` restores all of the above and continues the **same** MLflow run, so its curves continue in one place. |
| **MLflow** | *Params:* the whole flattened config, parameter count and thread count. *Metrics per epoch:* train/val loss and accuracy, learning rate, epoch time, data-wait time, compute time, throughput. *Final metrics:* test accuracy and peak memory. *Artifacts:* the resolved `config.yaml`, `history.csv`, `summary.json` and `best.pt`. |

The same files are also written to `results/runs/<run_name>/`. `results/tables/mlflow_runs.csv` lists all 33 runs logged to the `lab06` experiment. That includes a first smoke test, plus a first pass of the worker and batch studies that the later runs replaced (see Task 3). `mlruns/` and `results/checkpoints/` are not committed, because they are fully reproducible.

## Task 2: Profile of one epoch (`results/profile/`)

One full epoch (430 batches of 128, `num_workers=0`) under `torch.profiler`, with each phase wrapped in `record_function`. The profiled epoch took 12.98 s, against 12.04 s without the profiler, so profiler overhead is about 8%.

| Phase | Time | Share |
|---|---|---|
| Data loading | 2.74 s | **21.1%** |
| Forward pass (incl. loss) | 2.76 s | **21.3%** |
| Backward pass | 7.30 s | **56.2%** |
| Optimizer step (Adam + zero_grad) | 0.17 s | **1.3%** |
| Other (loop) | 0.01 s | 0.1% |

The full op list is in `results/profile/profiler_top_ops.txt`. Most of the time goes to **convolution backward** (`aten::convolution_backward`, 6.3 s, about 49% of the epoch). The backward pass costs 2.6× the forward pass. That is more than the usual ~2×, because the forward pass uses the fast NNPACK convolution while backward falls back to a slower path. Data loading takes a fifth of the epoch because, with 0 workers, the main process converts every image to PIL, then to a tensor, then normalises it, one image at a time, while the model waits. The optimizer step hardly matters with only 20k parameters.

## Task 3: num_workers (`results/tables/workers_bench.csv`, `results/plots/workers_bench.png`)

![num_workers study](results/plots/workers_bench.png)

**Note on method.** My first pass simply trained 2–3 epochs per worker count. Its results were inconsistent: the same setting differed by up to 2× between passes, because other apps were competing for the CPU. That pass also hid a cost, described below. So I wrote `workers_bench.py`, which measures each worker count in one process, interleaved over 3 rounds, and takes the median. For each worker count it measures:
- the **data loader on its own**;
- **compute on its own** (the same batch already in memory, so no loading);
- the **full training step** in steady state;
- **worker start-up** time.

| num_workers | Start-up per epoch | Loader alone (samples/s) | Compute alone (samples/s) | Training (samples/s) | Estimated epoch |
|---|---|---|---|---|---|
| 0 | 0.0 s | 28,285 | 6,025 | 4,941 | **11.1 s** |
| 1 | 1.8 s | 26,938 | 6,025 | 5,865 | **11.2 s** |
| 2 | 3.7 s | 51,170 | 6,025 | 5,992 | 12.8 s |
| 4 | 7.5 s | 87,825 | 6,025 | 5,940 | 16.7 s |
| 8 | 15.0 s | 115,738 | 6,025 | 5,468 | 25.1 s |

Estimated epoch = start-up + 55,000 / training throughput.

**The bottleneck is compute, not data loading.**
- Even one process can load about 28k images/s, 4.7× faster than the model can train on them (6k/s).
- With 0 workers, loading and compute run **one after the other**: 1/28,285 + 1/6,025 per sample predicts 4,967 samples/s, and 4,941 was measured.
- With 1 or more workers, loading **overlaps** with compute and training reaches the compute ceiling (about 5,900–6,000/s). Adding more workers cannot go beyond that ceiling.
- At 8 workers, steady-state speed drops and varies more. The workers compete with PyTorch's 8 compute threads for the 8 cores.

**The hidden cost is worker start-up.** On macOS each worker is a new Python process (*spawn*). It must import PyTorch and receive a copy of the dataset, which takes about 1.8 s **per worker**. By default (`persistent_workers=False`) this is paid again **every epoch**. With it, 1 worker only breaks even with 0 workers, and more workers are slower. Start-up happens inside `iter(loader)`. My first version of `train.py` started its epoch timer after that call, so it did not count start-up. I fixed this (the timer now starts before `iter()`) and reran the batch and accumulation studies.

**Best setting:** `num_workers=1` (or 2) **with `persistent_workers=True`**. Start-up is then paid once, and every later epoch runs at the compute ceiling, about 9.4 s instead of 11.1 s, which is **about 15% faster**. All later studies use 1 persistent worker. Because training is compute-bound, any further speed-up has to come from the model side: a faster convolution backward, a GPU (MPS), or a smaller model.

## Task 4: Batch size (`results/tables/batch.csv`, `results/plots/batch.png`)

Adam, lr 1e-3 for every batch size (no lr scaling), 5 epochs, 1 persistent worker. Throughput is the median over the 5 epochs. Epoch 1 also includes the one-off ~2 s worker start-up, so the median leaves it out.

| Batch | Steps/epoch | Throughput (samples/s) | Epoch time | Peak RSS | RSS increase during training | Rough activation memory (estimate) | Val acc | **Test acc (5 epochs)** |
|---|---|---|---|---|---|---|---|---|
| 32 | 1,719 | 5,145 | 10.7 s | 542 MB | 94 MB | 6 MB | 0.9060 | **0.9035** |
| 64 | 860 | 5,609 | 9.8 s | 610 MB | 162 MB | 12 MB | 0.8954 | 0.8971 |
| 128 | 430 | 5,706 | 9.6 s | 504 MB | 100 MB | 25 MB | 0.8944 | 0.8926 |
| 256 | 215 | 6,259 | 8.8 s | 585 MB | 137 MB | 50 MB | 0.8844 | 0.8843 |
| 512 | 108 | **6,502** | 8.5 s | 602 MB | 154 MB | 100 MB | 0.8786 | 0.8805 |

![Batch-size study](results/plots/batch.png)

- **Throughput** goes up 26% from batch 32 to 512. Bigger batches mean fewer Python loop passes, fewer optimizer steps, and larger, more efficient matrix operations. The gain is modest because a CPU's cores are already fairly busy at batch 32.
- **Accuracy goes down** as the batch grows: 90.4% → 88.1% after 5 epochs. With a fixed lr and a fixed number of epochs, batch 512 takes 16× fewer optimizer steps (108 vs 1,719 per epoch), so it has simply learned less. Under a fixed epoch budget, the small batch wins on accuracy and the large batch on speed. Scaling the lr with the batch size would narrow the gap.
- **Memory.** The peak measured for the whole process (RSS) is noisy and does not rise steadily with batch size. PyTorch's CPU memory allocator keeps freed memory for reuse, and the baseline itself varies by about ±50 MB between runs. The tensors that actually scale with batch size are the activations kept for the backward pass. By estimate, that is about 0.2 MB per image for this CNN: the conv/ReLU/pool outputs (41.7k floats) plus the max-pool indices. That gives about 6 MB at batch 32 and 100 MB at batch 512. These are small next to the ~450 MB taken by Python, PyTorch and the dataset, which is why RSS hides the trend. On a GPU (Labs 7+) or a small device, this per-image activation memory is what limits the batch size.

## Task 5: Schedules and optimizers (`results/tables/schedules.csv`, `results/plots/schedules.png`)

Each run gets the same 10-epoch budget, with batch 128 and seed 42. Settings:
- **SGD:** lr 0.05, momentum 0.9.
- **Adam:** lr 1e-3.
- **StepLR:** ×0.3 every 4 epochs.
- **Cosine:** T_max = 10.
- **ReduceLROnPlateau:** watches validation loss, factor 0.3, patience 1.

| Optimizer | Schedule | Final train loss | Best val acc | Final val acc | **Test acc** |
|---|---|---|---|---|---|
| SGD + momentum | StepLR | 0.171 | 0.9104 | 0.9094 | 0.9107 |
| SGD + momentum | **Cosine** | **0.163** | **0.9110** | **0.9110** | **0.9126** |
| SGD + momentum | Plateau | 0.172 | 0.9060 | 0.9060 | 0.9078 |
| Adam | StepLR | 0.220 | 0.9044 | 0.9044 | 0.8997 |
| Adam | Cosine | 0.215 | 0.9062 | 0.9062 | 0.9005 |
| Adam | Plateau | 0.196 | 0.9082 | 0.9082 | 0.9028 |

![Schedules](results/plots/schedules.png)

- **SGD + momentum beat Adam with all three schedules:** +0.5 to +1.2 points test accuracy, and clearly lower training loss. SGD at lr 0.05 learns much faster in the first 2 epochs (87.2% vs 84.7% validation accuracy after epoch 1). Adam at 1e-3 is the "safe default" from Lab 3, but it is too cautious for a model this small over only 10 epochs.
- **Cosine was best for SGD.** It lowers the lr smoothly from the first epoch and ends almost at zero (0.0012), so the last epochs fine-tune and the validation curve stops jumping around. StepLR's jumps are visible as steps in the loss.
- **ReduceLROnPlateau reacts late.** It only lowered the lr after epoch 7 (SGD) and epoch 8 (Adam), so it spent most of the budget at full lr. It came last for SGD. For Adam it helped a little, by keeping the lr high for longer.
- **Caveat:** this is one seed per setting, and epoch-to-epoch validation accuracy moves by about ±0.5 points. So the SGD-vs-Adam gap (about 1 point) is a real result, but the order of the schedules within each optimizer is only a tendency.

## Task 6: Gradient accumulation (`results/tables/accumulation*.csv`, `results/plots/accumulation.png`)

Batch 256 (1 step per batch) against batch 64 with 4 accumulation steps, both 10 epochs with Adam 1e-3.

Implementation: each micro-batch's summed loss is divided by the number of samples in its accumulation group, and the optimizer steps after every 4th micro-batch. The 4 micro-batches of 64 are exactly the same 256 images as one batch of 256, because the sampler order is the same. So the update is mathematically identical, including the smaller last group of 216 images. (Dividing every micro-batch's mean loss by 4 would weight that last group wrongly.)

| | Batch 256 | 64 × 4 accumulated | Largest difference over 10 epochs |
|---|---|---|---|
| Training loss | 0.6140 → 0.2334 | 0.6140 → 0.2333 | 0.0001 |
| Validation accuracy | 0.8428 → 0.9014 | 0.8424 → 0.9010 | 0.0010 |
| **Test accuracy** | **0.8964** | **0.8964** | 0 |
| Throughput | 6,159 samples/s | 5,674 samples/s | −8% |
| Rough activation memory | 50 MB | 12.5 MB | 4× less |

![Gradient accumulation](results/plots/accumulation.png)

The two curves lie on top of each other. The tiny differences (about 1e-4 in loss) come from floating-point addition happening in a different order, not from different updates. Accumulation costs about 8% throughput, because four small batches use the CPU less efficiently than one large one. In exchange it needs a quarter of the activation memory. That is exactly the trade-off for fitting a large effective batch on a memory-limited device.

## Task 7: Interrupt and resume (`results/tables/resume.csv`, `results/plots/resume.png`)

Two runs, both Adam with a cosine schedule over 10 epochs:
- **Full:** trained straight through.
- **Interrupted:** stopped after epoch 3 (`train.stop_after_epoch=3`, which simulates a crash after the checkpoint is written). A **new process** then resumed it from `last.pt`.

![Resume](results/plots/resume.png)

The resumed run is **identical** to the uninterrupted one: the difference is exactly 0.0 in training loss and validation accuracy at every epoch from 1 to 10. The learning rate also carries on correctly (epoch 4 resumes at 7.94e-4, the same value as the full run). This works because the checkpoint holds everything the next epoch depends on:
- the model weights;
- Adam's momentum state;
- the scheduler's position;
- all random-number states;
- the per-epoch shuffle seed.

If any one of these were left out, I would expect a visible jump at epoch 4. For example, restarting Adam with empty momentum would change the update size at epoch 4. (I did not run that test.) In MLflow, both halves log to the same run, so the curve continues in one place.

## Task 8: Project proposal

The draft is in [`project/proposal.md`](../project/proposal.md). It proposes predicting whether a golfer finishes in the top 10 of their next tournament from their recent strokes-gained form (PGA Tour data 2015–2022), for a phone app used by golf fans and fantasy golf players. The targets are ROC-AUC ≥ 0.70 on the 2022 season, p95 latency ≤ 50 ms at batch 1 on 1 CPU thread, and a model of ≤ 5 MB. The planned optimization is structured neuron pruning of an MLP (about 0.5 MB), to find the smallest model within 0.01 AUC of the original. Name, student ID and the personal-motivation sentence still need filling in before submission.

## Conclusions

1. **This CNN's training is compute-bound, and the backward pass dominates.** Convolution backward alone takes about half the epoch. Data loading looked like 21% of the time only because, with 0 workers, it runs one step after the other with compute. One background worker hides it completely.
2. **More workers is not automatically better.** On macOS each worker costs about 1.8 s of start-up per epoch unless `persistent_workers=True`, and extra workers compete with compute threads for CPU cores. The best setting was 1 persistent worker, about 15% faster than 0. Measuring each part on its own showed this, where the simple end-to-end sweep was too noisy to tell.
3. **The trade-offs are clear under a fixed budget:**
   - Larger batches give up to 26% more throughput but lower accuracy, because there are fewer update steps.
   - SGD+momentum with a cosine schedule was the best optimizer setup (91.3% test accuracy after 10 epochs, against 88.7% for Lab 3's 5 epochs of Adam).
   - Gradient accumulation reproduces large-batch training almost exactly, at a quarter of the activation memory.
   - A complete checkpoint makes resuming exactly identical to never stopping.

# Lab 3: Architectures and their costs

## Goal

Build three kinds of network (an MLP, a CNN and a small Transformer) for Fashion-MNIST, then compare how big they are, how much computing they need (FLOPs), how fast they predict and how accurate they are.

## Method

- **Code:** `src/models.py` (the three models) and `src/lab03.py` (everything else). Run with `cd lab03/src && python lab03.py`. It takes about 3 minutes.
- **Computer:** Apple M2 laptop, CPU only, 8 PyTorch threads.
- **Data:** Fashion-MNIST from `torchvision`, with `ToTensor()` and `Normalize((0.2860,), (0.3530,))`. The official 60k training images are split into 55k for training and 5k for validation (seed 42). The official 10k test images are used for the final accuracy. Batch size 128.
- **Models:** built exactly as the manual lists them:
  - **MLP:** 784 → 256 → 128 → 10, with ReLU.
  - **CNN:** Conv 1→16 → ReLU → MaxPool → Conv 16→32 → ReLU → MaxPool → Linear 1568→10.
  - **Attention:** 16 patches of 7×7 → Linear 49→64 → 2 Transformer encoder layers (d_model 64, 4 heads, feed-forward 128) → mean → Linear 64→10. I added one thing: a learned position vector for each patch (1,024 parameters). Without it the model cannot tell where in the image a patch came from, because attention does not see order.
- **Parameters:** `torchinfo.summary` (full output in `results/torchinfo_summaries.txt`).
- **FLOPs by hand:** the Chapter 4 formulas, counting 1 multiply-add as 2 FLOPs and leaving out biases, ReLU, pooling, softmax and LayerNorm. These are compared with `thop.profile`. thop reports multiply-adds, so its number is doubled.
- **Latency:** one random input, `eval()` mode, no gradients. 10 warm-up runs, then the median of 100 runs at batch 1 and of 20 runs at batch 128.
- **Training:** 5 epochs, Adam, learning rate 1e-3, cross-entropy loss, seed 42. Validation accuracy is recorded after each epoch, and test accuracy once at the end. Trained weights are saved as `results/*.pt`.

## Results

### Size, speed and accuracy (`results/results.csv`)

| Model | Parameters | FLOPs (hand) | FLOPs (thop ×2) | Latency, batch 1 | Latency, batch 128 | Per image at 128 | Train time/epoch | Test accuracy |
|---|---|---|---|---|---|---|---|---|
| MLP | 235,146 | 469,504 | 469,504 | 0.032 ms | 0.11 ms | 0.0009 ms | 2.4 s | 0.8775 |
| CNN | 20,490 | 2,063,488 | 2,063,488 | 0.119 ms | 4.94 ms | 0.039 ms | 12.0 s | **0.8865** |
| Attention | 71,818 | 2,329,856 | 101,632 | 0.358 ms | 5.62 ms | 0.044 ms | 13.0 s | 0.8574 |

**The models are not "similar size".** The manual aims for 100k–150k parameters each, but the layer sizes it gives produce 235k (MLP), 20k (CNN) and 72k (Attention). I kept the manual's exact layers rather than changing them, so the comparison should be read with this in mind. The MLP has 11× more parameters than the CNN but needs 4× fewer FLOPs.

Latency times change by roughly ±10% between runs. The accuracies are the same every run.

### FLOPs for one layer of each type (`results/layer_flops.csv`)

| Layer | Formula | By hand | thop ×2 |
|---|---|---|---|
| Linear 784→256 (MLP layer 1) | 2 × 784 × 256 | 401,408 | 401,408 |
| Conv2d 16→32, 3×3, output 14×14 (CNN layer 2) | 2 × 3 × 3 × 16 × 32 × 14 × 14 | 1,806,336 | 1,806,336 |
| Transformer encoder layer (seq 16, d 64, ff 128) | see below | 1,114,112 | **0** |

Hand count for one encoder layer (`results/encoder_layer_flops_breakdown.csv`):

| Part | Formula | FLOPs |
|---|---|---|
| Q, K, V projections | 2 × 16 × 64 × 3 × 64 | 393,216 |
| Attention scores QKᵀ | 2 × 16² × 64 | 32,768 |
| Scores × V | 2 × 16² × 64 | 32,768 |
| Output projection | 2 × 16 × 64 × 64 | 131,072 |
| Feed-forward (64→128→64) | 2 × 16 × 64 × 128 × 2 | 524,288 |
| **Total** | | **1,114,112** |

**Why thop gets the attention layer wrong.** For the Linear and Conv layers, thop and the hand count match exactly. thop does not count biases either. For the Transformer layer thop reports 0:

1. thop has no counting rule for `TransformerEncoderLayer` or `MultiheadAttention`, so it gives them 0 (it prints a warning). Once a module has a count, thop does not look inside it. So it never counts the feed-forward `Linear` layers inside the encoder, even though it knows how to count a `Linear`.
2. Even with a rule, the attention maths (Q/K/V projections, QKᵀ, softmax, × V) happens inside one PyTorch function call, not through separate layers that thop could watch. In `eval()` mode PyTorch also runs the whole encoder layer as one fused "fast path" call.

So for the whole Attention model, thop only counts the patch embedding (100,352) and the output layer (1,280), which is 101,632. That is 4% of the real ~2.33 M. A profiling tool only counts what it has rules for, so new layer types need checking by hand.

### Training (`results/training_history.csv`)

| Epoch | MLP val acc | CNN val acc | Attention val acc |
|---|---|---|---|
| 1 | 0.8468 | 0.8628 | 0.8084 |
| 2 | 0.8606 | 0.8770 | 0.8394 |
| 3 | 0.8724 | 0.8822 | 0.8508 |
| 4 | 0.8794 | 0.8908 | 0.8494 |
| 5 | 0.8832 | 0.8914 | 0.8620 |

All three are still improving at epoch 5. The Attention model starts lowest and learns most slowly.

### Trade-off plots (`results/tradeoffs.png`)

![Accuracy against parameters and latency](results/tradeoffs.png)

## Explanation: which architecture is most cost-effective? (Ch. 4.6–4.7)

- **MLP: dense, regular access, few FLOPs, many weights.** Each weight is used once per image. The work is three matrix multiplies, which are the operation CPUs and their libraries are best at, with contiguous memory reads. At batch 128 those weights are reused 128 times, so it is extremely fast (under 0.001 ms per image). The cost is memory: 235k weights (about 0.9 MB) is most of what it stores, and it ignores the fact that nearby pixels are related.
- **CNN: weight sharing, many FLOPs per weight.** Each 3×3 kernel is reused at every position in the image, so it has 11× fewer parameters than the MLP (80 KB) yet does 4× more FLOPs. This reuse is a good fit for "spatial locality", and it gives the best accuracy. But the sliding window creates large activation maps (16×28×28 after layer 1) that must be written and read again. That memory traffic, not the weights, makes it 4× slower than the MLP at batch 1 and about 40× slower at batch 128.
- **Attention: many small, irregular operations.** It has a similar FLOP count to the CNN, but it is split into many small steps: reshaping patches, 4 heads of 16×16 score matrices, softmax, LayerNorm, residual adds. Each step moves data around for little arithmetic (low arithmetic intensity), and fixed overhead per operation dominates at batch 1 (0.36 ms, 11× the MLP). The seq² term is tiny here (16 patches), so attention's main strength, connecting distant parts of the input, adds little on 28×28 images. It is also the least accurate after 5 epochs.

**Verdict:** the **CNN** is the most cost-effective model overall. It is the most accurate (88.65%) and the smallest (20k parameters, 11× smaller than the MLP). Its 0.12 ms single-image latency is still far below any realistic budget. The **MLP** wins only when raw throughput on a CPU is what matters: it is 0.9 points less accurate but much faster in large batches. The **Attention** model is the worst on every measure for this task. I will use the CNN as the "best Lab 3 model" in Lab 6.

## Conclusions

1. Parameter count and compute are different costs. The MLP has the most parameters but the fewest FLOPs, while the CNN has the fewest parameters but 4× the MLP's FLOPs. Weight sharing trades memory for computation.
2. FLOPs do not predict latency well. The CNN and Attention models have similar FLOPs, but Attention is 3× slower at batch 1, because it runs many small operations with poor arithmetic intensity. How data moves through memory matters as much as how much arithmetic is done.
3. Profiling tools can be silently wrong. thop matched the hand count exactly for Linear and Conv, but counted 0 for a Transformer layer, missing 96% of the Attention model's FLOPs. Hand calculations are needed to catch this.

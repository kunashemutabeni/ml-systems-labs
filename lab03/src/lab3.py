import os, json, time, random, statistics
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchinfo import summary
from thop import profile

# Seeds (required: 42)
random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
dev = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "lab03/results"; os.makedirs(OUT, exist_ok=True)

# 1. Data
tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
full = datasets.FashionMNIST(root="data", train=True, download=True, transform=tf)
test = datasets.FashionMNIST(root="data", train=False, download=True, transform=tf)
train, val = random_split(full, [55000, 5000], generator=torch.Generator().manual_seed(42))
tl = DataLoader(train, 128, shuffle=True)
vl = DataLoader(val, 128)
te = DataLoader(test, 128)

# 2. Models
mlp = nn.Sequential(nn.Flatten(), nn.Linear(784,256), nn.ReLU(),
                    nn.Linear(256,128), nn.ReLU(), nn.Linear(128,10))

cnn = nn.Sequential(nn.Conv2d(1,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Flatten(), nn.Linear(32*7*7,10))

class ViT(nn.Module):
    def __init__(s):
        super().__init__()
        s.proj = nn.Linear(49, 64)
        layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True)
        s.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        s.head = nn.Linear(64, 10)
    def forward(s, x):
        B = x.size(0)
        p = x.unfold(2,7,7).unfold(3,7,7).reshape(B, 16, 49)   # 16 patches of 7x7
        return s.head(s.enc(s.proj(p)).mean(1))                # mean pool

models = {"MLP": mlp, "CNN": cnn, "Attn": ViT()}
for m in models.values(): m.to(dev)

# 3a. Parameters + torchinfo summaries
P = {}
for n, m in models.items():
    s = summary(m, input_size=(1,1,28,28), verbose=0)
    print(s)
    open(f"{OUT}/{n}_summary.txt", "w").write(str(s))
    P[n] = sum(p.numel() for p in m.parameters())
print("params", P)

# 3b. Hand-calculated FLOPs (FLOPs = 2 x MACs), one layer each
seq, d = 16, 64
hand = {
    "Linear 784->256": 2*784*256,
    "Conv2d 16->32 (14x14 out)": 2*3*3*16*32*14*14,
    "Attn QKV": 2*seq*d*3*d,
    "Attn scores": 2*seq*seq*d,
    "Attn x V": 2*seq*seq*d,
    "Attn out proj": 2*seq*d*d,
    "FFN (2 linears)": 2*seq*d*128*2,
}
hand["Attn layer total"] = sum(hand[k] for k in
    ["Attn QKV","Attn scores","Attn x V","Attn out proj","FFN (2 linears)"])
print("hand FLOPs", hand)

# 3c. thop (reports MACs; x2 for FLOPs)
thop_res = {}
for n, m in models.items():
    try:
        macs, _ = profile(m, inputs=(torch.randn(1,1,28,28).to(dev),), verbose=False)
        thop_res[n] = {"MACs": macs, "FLOPs_x2": 2*macs}
    except Exception as e:
        thop_res[n] = {"error": str(e)}
print("thop", thop_res)

# 3d. Latency: warm-up, then median of 100 (bs=1) and 20 (bs=128)
@torch.no_grad()
def latency(m, bs, runs):
    m.eval(); x = torch.randn(bs,1,28,28, device=dev)
    for _ in range(10): m(x)
    ts = []
    for _ in range(runs):
        if dev == "cuda": torch.cuda.synchronize()
        t = time.perf_counter(); m(x)
        if dev == "cuda": torch.cuda.synchronize()
        ts.append((time.perf_counter()-t)*1000)
    return statistics.median(ts)

lat = {n: {"bs1_ms": latency(m,1,100), "bs128_ms": latency(m,128,20)} for n, m in models.items()}
print("latency", lat)

# 4. Train 5 epochs, Adam lr=1e-3
def evaluate(m, loader):
    m.eval(); c = 0
    with torch.no_grad():
        for x, y in loader:
            c += (m(x.to(dev)).argmax(1) == y.to(dev)).sum().item()
    return c / len(loader.dataset)

acc = {}
for n, m in models.items():
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for ep in range(5):
        m.train()
        for x, y in tl:
            opt.zero_grad()
            F.cross_entropy(m(x.to(dev)), y.to(dev)).backward()
            opt.step()
        print(n, "epoch", ep, "val_acc", round(evaluate(m, vl), 4), flush=True)
    acc[n] = round(evaluate(m, te), 4)
print("test acc", acc)

# 5. Plots
fig, ax = plt.subplots(1, 2, figsize=(10,4))
for n in models:
    ax[0].scatter(P[n], acc[n], s=80); ax[0].annotate(n, (P[n], acc[n]))
    ax[1].scatter(lat[n]["bs1_ms"], acc[n], s=80); ax[1].annotate(n, (lat[n]["bs1_ms"], acc[n]))
ax[0].set(xlabel="Parameters", ylabel="Test accuracy", title="Accuracy vs parameters")
ax[1].set(xlabel="Latency, batch 1 (ms)", ylabel="Test accuracy", title="Accuracy vs latency")
plt.tight_layout(); plt.savefig(f"{OUT}/tradeoff.png", dpi=150)

# Save every number
with open(f"{OUT}/metrics.json", "w") as f:
    json.dump({"params": P, "hand_flops": hand, "thop": thop_res,
               "latency_ms": lat, "test_acc": acc}, f, indent=2)
print("saved to", OUT)
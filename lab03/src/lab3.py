
import time, statistics, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchinfo import summary
from thop import profile

torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Data
tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
full = datasets.FashionMNIST("data", train=True, download=True, transform=tf)
test = datasets.FashionMNIST("data", train=False, download=True, transform=tf)
train, val = random_split(full, [55000, 5000], generator=torch.Generator().manual_seed(0))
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
        p = x.unfold(2,7,7).unfold(3,7,7)          
        p = p.reshape(B, 16, 49)                   
        return s.head(s.enc(s.proj(p)).mean(1))    

models = {"MLP": mlp, "CNN": cnn, "Attn": ViT()}
for m in models.values(): m.to(dev)

# 3a. Params
for n, m in models.items():
    summary(m, input_size=(1,1,28,28), verbose=0)
    print(n, sum(p.numel() for p in m.parameters()))


lin  = 2*784*256                       
conv = 2*3*3*16*32*14*14               
seq, d = 16, 64
qkv   = 2*seq*d*(3*d)                  
score = 2*seq*seq*d                    
av    = 2*seq*seq*d                    
outp  = 2*seq*d*d                      
ffn   = 2*seq*d*128*2                  
print(lin, conv, qkv+score+av+outp+ffn)   


for n, m in models.items():
    macs, params = profile(m, inputs=(torch.randn(1,1,28,28).to(dev),), verbose=False)
    print(n, "thop MACs", macs, "-> FLOPs", 2*macs)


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

lat = {n: (latency(m,1,100), latency(m,128,20)) for n, m in models.items()}
print(lat)

# 4. Train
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
        print(n, ep, "val", evaluate(m, vl))
    acc[n] = evaluate(m, te)
print(acc)


import matplotlib.pyplot as plt
P = {n: sum(p.numel() for p in m.parameters()) for n, m in models.items()}
fig, ax = plt.subplots(1, 2, figsize=(10,4))
for n in models:
    ax[0].scatter(P[n], acc[n], s=80); ax[0].annotate(n, (P[n], acc[n]))
    ax[1].scatter(lat[n][0], acc[n], s=80); ax[1].annotate(n, (lat[n][0], acc[n]))
ax[0].set(xlabel="Params", ylabel="Test acc", title="Acc vs params")
ax[1].set(xlabel="Latency bs=1 (ms)", ylabel="Test acc", title="Acc vs latency")
plt.tight_layout(); plt.savefig("tradeoff.png")

plt.savefig("results/tradeoff.png")
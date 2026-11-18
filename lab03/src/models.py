# Lab 3: the three Fashion-MNIST models (also used again in later labs)

import torch
from torch import nn


class MLP(nn.Module):
    # Flatten 784 -> 256 -> 128 -> 10
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    # Two 3x3 conv blocks, then one linear layer
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16 x 14 x 14
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 32 x 7 x 7
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        )

    def forward(self, x):
        return self.net(x)


class PatchTransformer(nn.Module):
    # 28x28 image -> 16 patches of 7x7 -> 2 Transformer encoder layers -> mean -> 10 classes
    def __init__(self, patch=7, d_model=64, nhead=4, ff=128, layers=2):
        super().__init__()
        self.patch = patch
        self.n_patches = (28 // patch) ** 2
        self.embed = nn.Linear(patch * patch, d_model)
        # Learned position for each patch. Not in the manual's list, but without it the
        # model cannot tell where a patch came from (attention ignores order).
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 10)

    def forward(self, x):
        b = x.shape[0]
        p = self.patch
        # (b, 1, 28, 28) -> (b, 16, 49): each row is one 7x7 patch
        x = x.unfold(2, p, p).unfold(3, p, p)            # b, 1, 4, 4, 7, 7
        x = x.reshape(b, self.n_patches, p * p)
        x = self.embed(x) + self.pos
        x = self.encoder(x)
        return self.head(x.mean(dim=1))


MODELS = {"MLP": MLP, "CNN": CNN, "Attention": PatchTransformer}

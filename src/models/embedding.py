"""Part B encoder and inference loader. No training imports required."""

import torch
from torch import nn
from torch.nn import functional as F

ARCH = "lfw_residual_v1"


class DownBlock(nn.Module):
    """Reduce spatial size on both paths, then add corresponding features."""

    def __init__(self, cin, cout):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
        )
        self.skip = nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride=2, bias=False),
            nn.BatchNorm2d(cout),
        )

    def forward(self, x):
        return F.relu(self.main(x) + self.skip(x))


class FaceEncoder(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            DownBlock(24, 24),
            DownBlock(24, 48),
            DownBlock(48, 96),
            DownBlock(96, 128),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(128 * 4 * 4, dim, bias=False),
            nn.BatchNorm1d(dim),
        )

    def forward(self, x):
        if x.shape[1:] != (3, 112, 112):
            raise ValueError("Expected [batch, 3, 112, 112] RGB floats in [0,1]")
        h = self.features(2 * x - 1)
        return F.normalize(self.head(h).float(), p=2, dim=1)


def load_encoder(path, device="cpu"):
    """Return an eval-mode model and its complete inference contract."""
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    meta = bundle["meta"]
    if meta["architecture"] != ARCH:
        raise ValueError("Architecture mismatch")
    model = FaceEncoder(meta["dim"])
    model.load_state_dict(bundle["weights"], strict=True)
    return model.to(device).eval(), meta

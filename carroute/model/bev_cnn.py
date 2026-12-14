import torch
import torch.nn as nn


class BevEncoder(nn.Module):
    """BEV 占据图 (N,1,H,W) → (N,out_dim)。"""

    def __init__(self, in_channels=1, h=96, w=96, out_dim=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, h, w)
            feat_dim = self.features(dummy).shape[1]
        self.fc = nn.Linear(feat_dim, out_dim)
        self.out_dim = out_dim

    def forward(self, x):
        return self.fc(self.features(x))

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1, use_bn: bool = True, dropout: float = 0.0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=not use_bn)
        self.bn = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x, inplace=True)
        x = self.dropout(x)
        return x


class VisionCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 10,
        base_channels: int = 64,
        width_multiplier: float = 1.0,
        use_bn: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        c1 = int(base_channels * width_multiplier)
        c2 = int(c1 * 2)
        c3 = int(c2 * 2)

        self.stem = ConvBlock(3, c1, stride=1, use_bn=use_bn, dropout=dropout)
        self.stage1 = nn.Sequential(
            ConvBlock(c1, c1, stride=1, use_bn=use_bn, dropout=dropout),
            ConvBlock(c1, c2, stride=2, use_bn=use_bn, dropout=dropout),
        )
        self.stage2 = nn.Sequential(
            ConvBlock(c2, c2, stride=1, use_bn=use_bn, dropout=dropout),
            ConvBlock(c2, c3, stride=2, use_bn=use_bn, dropout=dropout),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c3, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.head(x)
        return x


def build_model(num_classes: int = 10) -> nn.Module:
    return VisionCNN(num_classes=num_classes)
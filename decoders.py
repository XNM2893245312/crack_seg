"""Single-input decoders for the same stride-16 fusion map."""

import torch
from torch import Tensor, nn

DECODERS = ("subpixel", "conv", "mlp", "aspp")


def conv_block(cin: int, cout: int, kernel: int, *, dilation: int = 1, groups: int = 1):
    return nn.Sequential(
        nn.Conv2d(
            cin,
            cout,
            kernel,
            padding=dilation * (kernel // 2),
            dilation=dilation,
            groups=groups,
            bias=False,
        ),
        nn.BatchNorm2d(cout),
        nn.GELU(),
    )


class ASPP(nn.Module):
    """Multi-rate context without additional RGB features."""

    def __init__(self, channels: int):
        super().__init__()
        self.branches = nn.ModuleList(
            [conv_block(channels, 32, 1)]
            + [conv_block(channels, 32, 3, dilation=r) for r in (2, 4, 6)]
        )
        self.project = conv_block(128, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.project(torch.cat([branch(x) for branch in self.branches], dim=1))


def up_block(cin: int, cout: int, method: str) -> nn.Sequential:
    if method == "subpixel":
        return nn.Sequential(
            conv_block(cin, cin, 3, groups=cin),
            nn.Conv2d(cin, 4 * cout, 1, bias=False),
            nn.PixelShuffle(2),
            nn.BatchNorm2d(cout),
            nn.GELU(),
        )
    return nn.Sequential(
        conv_block(cin, cout, 1 if method == "mlp" else 3),
        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
    )


class CrackDecoder(nn.Module):
    """Shared channel schedule and mask/edge heads. ASPP adds context to Conv."""

    def __init__(self, channels: int, method: str):
        super().__init__()
        if method not in DECODERS:
            raise ValueError(f"Unknown decoder: {method}")
        self.reduce = conv_block(channels, 128, 1)
        self.context = ASPP(128) if method == "aspp" else nn.Identity()
        widths = (128, 96, 64, 32, 16)
        self.up = nn.Sequential(
            *[up_block(cin, cout, method) for cin, cout in zip(widths, widths[1:])]
        )
        self.mask = nn.Conv2d(16, 1, 1)
        self.edge = nn.Conv2d(16, 1, 1)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        x = self.up(self.context(self.reduce(x)))
        return {"mask": self.mask(x), "edge": self.edge(x)}

"""Frozen DINOv3 with adaptive fusion of four transformer depths."""

from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from decoders import CrackDecoder
from dinov3.hub import backbones

BACKBONES = (
    "dinov3_vits16",
    "dinov3_vitb16",
    "dinov3_vitl16",
    "dinov3_vith16plus",
    "dinov3_vit7b16",
)
FUSIONS = ("last", "mean", "adaptive", "acmf")


class EdgePrior(nn.Module):
    """Aggregate Sobel magnitude over each patch before learning edge features."""

    def __init__(self, channels: int = 16):
        super().__init__()
        k = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        self.register_buffer("kernels", torch.stack([k, k.T]).unsqueeze(1))
        self.project = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

    def forward(self, image: Tensor, size: tuple[int, int]) -> Tensor:
        b, c, h, w = image.shape
        with torch.autocast(image.device.type, enabled=False):
            planes = image.float().reshape(b * c, 1, h, w)
            grad = F.conv2d(F.pad(planes, (1, 1, 1, 1), mode="replicate"), self.kernels)
            mag = torch.linalg.vector_norm(grad, dim=1).view(b, c, h, w)
            edge = F.adaptive_avg_pool2d(mag.mean(1, keepdim=True), size)
        return self.project(edge)


class LayerFusion(nn.Module):
    def __init__(self, embed_dim: int, mode: str, channels: int, hidden: int):
        super().__init__()
        if mode not in FUSIONS:
            raise ValueError(f"Unknown fusion mode: {mode}")
        count = 1 if mode == "last" else 4
        self.align = nn.ModuleList([nn.Conv2d(embed_dim, channels, 1) for _ in range(count)])
        self.edge = EdgePrior() if mode == "acmf" else None
        self.gate = None
        if mode in ("adaptive", "acmf"):
            inputs = 4 * channels + (16 if self.edge is not None else 0)
            self.gate = nn.Sequential(
                nn.Conv2d(inputs, hidden, 1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.GELU(),
                nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.GELU(),
                nn.Conv2d(hidden, 4, 1),
            )
            # Start close to equal mixing without blocking first-step gradients.
            nn.init.normal_(self.gate[-1].weight, std=0.01)
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self, features: tuple[Tensor, ...], image: Tensor) -> tuple[Tensor, Tensor]:
        maps = [proj(x) for proj, x in zip(self.align, features, strict=True)]
        b, _, h, w = maps[0].shape
        if self.gate is None:
            weights = maps[0].new_full((b, len(maps), h, w), 1 / len(maps))
        else:
            inputs = list(maps)
            if self.edge is not None:
                inputs.append(self.edge(image, (h, w)))
            weights = self.gate(torch.cat(inputs, dim=1)).float().softmax(dim=1)
        fused = sum(x * w.to(x.dtype) for x, w in zip(maps, weights.split(1, dim=1)))
        return fused, weights


class ACMF(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        decoder_type: str = "subpixel",
        fusion: str = "acmf",
        aligned_dim: int = 256,
        hidden: int = 128,
    ):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        depth = backbone.n_blocks
        self.layers = [depth * i // 4 - 1 for i in range(1, 5)]
        if fusion == "last":
            self.layers = self.layers[-1:]
        self.fusion = LayerFusion(backbone.embed_dim, fusion, aligned_dim, hidden)
        self.decoder = CrackDecoder(aligned_dim, decoder_type)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, image: Tensor, *, return_weights: bool = False) -> dict[str, Tensor]:
        with torch.no_grad():
            features = self.backbone.get_intermediate_layers(
                image, n=self.layers, reshape=True, norm=True
            )
        fused, weights = self.fusion(features, image)
        output = self.decoder(fused)
        if return_weights:
            output["weights"] = weights
        return output


def acmf(
    backbone_name: str,
    backbone_weights_path: str | Path,
    decoder_type: str = "subpixel",
    fusion: str = "acmf",
    aligned_dim: int = 256,
    hidden: int = 128,
) -> ACMF:
    """Load a local official DINOv3 state dict, independent of its file name."""
    if backbone_name not in BACKBONES:
        raise ValueError(f"Unsupported backbone: {backbone_name}")
    state = torch.load(backbone_weights_path, map_location="cpu", weights_only=True)
    factory = getattr(backbones, backbone_name)
    kwargs = {}
    if backbone_name == "dinov3_vitl16" and "local_cls_norm.weight" in state:
        kwargs["weights"] = backbones.Weights.SAT493M
    backbone = factory(pretrained=False, **kwargs)
    backbone.load_state_dict(state, strict=True)
    return ACMF(backbone, decoder_type, fusion, aligned_dim, hidden)

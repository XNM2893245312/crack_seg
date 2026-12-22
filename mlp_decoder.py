"""
MLPDecoder: Lightweight Pointwise-only Decoder (1×1 Convolutions)
=================================================================

A minimal decoder that upsamples the fused feature map using only 1×1
(pointwise) convolutions and bilinear interpolation — no spatial 3×3
convolutions.  This trades spatial reasoning capacity for a drastic
reduction in parameters and FLOPs.

Design Philosophy
-----------------
- **1×1 convolutions only** — each is a learned per-pixel MLP applied
  channel-wise; parameters scale as O(C_in × C_out) instead of O(9 × C_in × C_out).
- **No BatchNorm between upsampling stages** (optional lightweight
  LayerNorm to save parameters).
- **Two independent heads** for mask and edge logits, matching the
  contract of ``UltimateCrackLoss``.

Parameter Comparison (aligned_dim=256, target 64×64 → input 512×512)
--------------------------------------------------------------------
| Component          | ConvDecoder | MLPDecoder |
|--------------------|------------|------------|
| Up-block params    | 3×3 Conv    | 1×1 Conv   |
| Heads              | 3×3 Conv    | 1×1 Conv   |
| Total (approx)     | ~1.2 M      | ~0.2 M     |

When to use
-----------
- Rapid prototyping / hyper-parameter search
- Training on smaller datasets where heavy decoders overfit
- Deployment on edge devices with tight parameter budgets
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPDecoder(nn.Module):
    """
    Lightweight decoder using only 1×1 convolutions (pointwise MLPs).

    Parameters
    ----------
    in_channels : int
        Channels of the fused input feature (``aligned_dim``).
    hidden_channels : int
        Intermediate channel count for the upsampling pathway.
        Default 128 keeps the parameter count very low.
    num_upsamples : int
        Number of 2× upsampling steps (default 4 → 16× upsampling).
    use_layer_norm : bool
        Replace BatchNorm with LayerNorm for an even lighter footprint
        (useful when batch sizes are small or variable).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        num_upsamples: int = 4,
        use_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.num_upsamples = num_upsamples
        norm_cls = nn.LayerNorm if use_layer_norm else nn.BatchNorm2d

        # ----- progressive 1×1 channel projection -----
        ch = in_channels
        self.up_convs = nn.ModuleList()
        for _ in range(num_upsamples):
            self.up_convs.append(nn.Sequential(
                nn.Conv2d(ch, hidden_channels, kernel_size=1, bias=False),
                norm_cls(hidden_channels) if use_layer_norm
                else nn.BatchNorm2d(hidden_channels),
                nn.GELU(),
            ))
            ch = hidden_channels

        # ----- mask head (1×1 conv only) -----
        self.mask_head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1,
                      bias=False),
            norm_cls(hidden_channels) if use_layer_norm
            else nn.BatchNorm2d(hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

        # ----- edge head (1×1 conv only) -----
        self.edge_head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1,
                      bias=False),
            norm_cls(hidden_channels) if use_layer_norm
            else nn.BatchNorm2d(hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    def forward(
        self,
        fused: torch.Tensor,
        input_size: Tuple[int, int],
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            fused:  (B, C, h, w)  — fused feature from ACMF encoder
            input_size:  (H_in, W_in)  — original image size

        Returns:
            dict with ``"mask"`` (B,1,H,W) and ``"edge"`` (B,1,H,W) logits
        """
        x = fused
        for conv in self.up_convs:
            x = conv(x)
            x = F.interpolate(x, scale_factor=2.0, mode='bilinear',
                              align_corners=False)

        if x.shape[-2:] != input_size:
            x = F.interpolate(x, size=input_size, mode='bilinear',
                              align_corners=False)

        return {"mask": self.mask_head(x), "edge": self.edge_head(x)}


# ============================================================================
# Smoke test
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("MLPDecoder — Lightweight Pointwise-only Decoder")
    print("=" * 60)

    dec = MLPDecoder(in_channels=256, hidden_channels=128, num_upsamples=4)
    n_params = sum(p.numel() for p in dec.parameters())
    print(f"  Parameters: {n_params:,}")

    # Simulate ACMF fused feature: (B=2, C=256, h=16, w=16)
    fused = torch.randn(2, 256, 16, 16)
    out = dec(fused, input_size=(512, 512))
    print(f"  Input:  {fused.shape}")
    print(f"  mask:   {out['mask'].shape}")
    print(f"  edge:   {out['edge'].shape}")
    print("MLPDecoder runs successfully.")

"""
ConvDecoder: Progressive Upsampling Decoder (3×3 Convolutions)
===============================================================

A decoder that upsamples a fused feature map through a series of
3×3 Conv + BN + GELU blocks interleaved with 2× bilinear interpolation,
ending with dual heads for mask and edge prediction.

Designed for the ACMF pipeline — expects a fused feature from the
multi-layer fusion module and outputs raw logits compatible with
``UltimateCrackLoss``.

Comparison with other decoders in this project
----------------------------------------------
+------------------+----------+-----------+-------------+----------------------+
| Decoder          | Params*  | Ops       | Receptive   | Strength             |
+------------------+----------+-----------+-------------+----------------------+
| ConvDecoder      | ~1.2 M   | Highest   | Large       | Spatial detail       |
| MLPDecoder       | ~0.2 M   | Lowest    | Global      | Efficiency           |
| DeepLabV3Plus    | ~1.8 M   | Medium    | Multi-scale | ASPP + skip fusion   |
+------------------+----------+-----------+-------------+----------------------+
* approximate for aligned_dim=256, up_channels=(256,128,64,32)
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvDecoder(nn.Module):
    """
    Progressive upsampling decoder with 3×3 convolutions.

    Takes the fused feature map at patch-grid resolution and upsamples
    it back to the original image resolution through a series of
    (Conv3×3 + BN + GELU) blocks interleaved with 2× bilinear upsampling.

    Parameters
    ----------
    in_channels : int
        Channels of the fused input feature (typically ``aligned_dim``).
    up_channels : Tuple[int, ...]
        Channel counts for each upsampling stage.  Length determines the
        number of 2× upsampling steps (4 entries → 4 × 2× = 16× upsampling).
    """

    def __init__(
        self,
        in_channels: int,
        up_channels: Tuple[int, ...] = (256, 128, 64, 32),
    ) -> None:
        super().__init__()
        self.num_upsamples = len(up_channels)

        # ----- upsampling blocks -----
        prev_ch = in_channels
        self.up_blocks = nn.ModuleList()
        for ch in up_channels:
            self.up_blocks.append(nn.Sequential(
                nn.Conv2d(prev_ch, ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(ch),
                nn.GELU(),
            ))
            prev_ch = ch

        final_ch = up_channels[-1]

        # ----- mask head -----
        self.mask_head = nn.Sequential(
            nn.Conv2d(final_ch, final_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(final_ch),
            nn.GELU(),
            nn.Conv2d(final_ch, 1, kernel_size=1),
        )

        # ----- edge head -----
        self.edge_head = nn.Sequential(
            nn.Conv2d(final_ch, final_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(final_ch),
            nn.GELU(),
            nn.Conv2d(final_ch, 1, kernel_size=1),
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
        for blk in self.up_blocks:
            x = blk(x)
            x = F.interpolate(x, scale_factor=2.0, mode='bilinear',
                              align_corners=False)

        # snap to exact input size (handles non-power-of-2 inputs)
        if x.shape[-2:] != input_size:
            x = F.interpolate(x, size=input_size, mode='bilinear',
                              align_corners=False)

        return {"mask": self.mask_head(x), "edge": self.edge_head(x)}

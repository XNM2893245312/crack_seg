import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import List
from deeplabv3p_decoder import DINODeepLabV3PlusDecoder

from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.hub.backbones import (
    dinov3_vits16,
    dinov3_vitb16,
    dinov3_vitl16,
    dinov3_vit7b16,
)


DINOv3_MODEL_FACTORIES = {
    "dinounet_s": dinov3_vits16,
    "dinounet_b": dinov3_vitb16,
    "dinounet_l": dinov3_vitl16,
    "dinounet_7b": dinov3_vit7b16,
}


DINOv3_INTERACTION_INDEXES = {
    "dinounet_s": [2, 5, 8, 11],
    "dinounet_b": [2, 5, 8, 11],
    "dinounet_l": [4, 11, 17, 23],
    "dinounet_7b": [9, 19, 29, 39],
}


DINOv3_MODEL_INFO = {
    "dinounet_s": {
        "embed_dim": 384,
    },
    "dinounet_b": {
        "embed_dim": 768,
    },
    "dinounet_l": {
        "embed_dim": 1024,
    },
    "dinounet_7b": {
        "embed_dim": 4096,
    },
}


def load_dinov3_model(
    model_name: str,
    pretrained_path: str = None,
) -> DinoVisionTransformer:

    if model_name not in DINOv3_MODEL_FACTORIES:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    model_factory = DINOv3_MODEL_FACTORIES[model_name]

    if pretrained_path and os.path.exists(pretrained_path):

        print(f"Loading custom pretrained weights: {pretrained_path}")

        model = model_factory(pretrained=False)

        state_dict = torch.load(pretrained_path, map_location="cpu")

        model.load_state_dict(state_dict, strict=True)

    else:

        print(f"Loading official pretrained {model_name}")

        model = model_factory(pretrained=True)

    print("Freeze DINOv3 backbone.")

    for p in model.parameters():
        p.requires_grad = False

    return model


class ConvBNReLU(nn.Sequential):

    def __init__(self, in_ch, out_ch, k=1, s=1, p=0):
        super().__init__(nn.Conv2d
                        (in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
                        nn.BatchNorm2d(out_ch),
                        nn.ReLU(inplace=True),
                        )

class EdgeGate(nn.Module):
    def __init__(self, ch):
        super().__init__()

        self.edge = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False),
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True)
        )

        self.attn = nn.Sequential(
            nn.Conv2d(ch, ch // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch // 8, ch, 1),
            nn.Sigmoid()
        )

    def forward(self, vit_feat, cnn_feat):
        edge = self.edge(cnn_feat)
        attn = self.attn(edge)

        return vit_feat * (1 + attn) + edge

class RawDINOEncoder(nn.Module):

    """
    输出:

    skips = [
        feat_2x,
        feat_4x,
        feat_8x,
        feat_16x
    ]
    """

    def __init__(self, backbone: DinoVisionTransformer, interaction_indexes: List[int], target_channels=(64, 128, 256, 512), embed_dim=768):
        super().__init__()
        self.backbone = backbone
        self.interaction_indexes = interaction_indexes
        embed_dim = backbone.embed_dim
        self.target_channels = target_channels

        ch2, ch4, ch8, ch16 = target_channels  # 64, 128, 256, 512

        self.edge_gate_4x = EdgeGate(ch4)
        self.edge_gate_8x = EdgeGate(ch8)
        self.edge_gate_16x = EdgeGate(ch16)

        # 真正的1/2边缘特征
        self.stem_2x = nn.Sequential(
            nn.Conv2d(3, ch2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch2),
            nn.ReLU(inplace=True),
        )

        # === ViT token投影 ===
        self.proj_4x = ConvBNReLU(embed_dim, ch4)   # embed_dim → 128
        self.proj_8x = ConvBNReLU(embed_dim, ch8)   # embed_dim → 256
        self.proj_16x = ConvBNReLU(embed_dim, ch16) # embed_dim → 512

        # === CNN特征对齐层 (通道转换 + 2x下采样) ===
        # feat_2x (H/2, 64ch) → (H/4, 128ch)  给 edge_gate_4x
        self.align_2x_to_4x = nn.Sequential(
            nn.Conv2d(ch2, ch4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch4),
            nn.ReLU(inplace=True),
        )
        # feat_4x (H/4, 128ch) → (H/8, 256ch)  给 edge_gate_8x
        self.align_4x_to_8x = nn.Sequential(
            nn.Conv2d(ch4, ch8, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch8),
            nn.ReLU(inplace=True),
        )
        # feat_8x (H/8, 256ch) → (H/16, 512ch) 给 edge_gate_16x
        self.align_8x_to_16x = nn.Sequential(
            nn.Conv2d(ch8, ch16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch16),
            nn.ReLU(inplace=True),
        )

    def _reshape_tokens(self, feat, H, W):

        B = feat.shape[0]
        patch_h = H // 16
        patch_w = W // 16
        expected_tokens = patch_h * patch_w

        # remove cls + register tokens (DINOv3 has 1 cls + 4 register tokens)
        if feat.shape[1] == expected_tokens + 5:
            feat = feat[:, 5:]
        elif feat.shape[1] != expected_tokens:
            raise RuntimeError(
                f"Unexpected token number: "
                f"{feat.shape[1]}, "
                f"expected {expected_tokens} "
                f"or {expected_tokens + 5}"
            )
        feat = feat.transpose(1, 2).reshape(B, -1, patch_h, patch_w)
        return feat

    def forward(self, x):
        B, C, H, W = x.shape
        # 灰度图兼容
        if C == 1:
            x_rgb = x.repeat(1, 3, 1, 1)
        elif C > 3:
            x_rgb = x[:, :3]
        else:
            x_rgb = x

        # === 1/2 CNN边缘特征 ===
        feat_2x = self.stem_2x(x_rgb)  # [B, 64, H/2, W/2]

        # === 原生DINO四层token (全部在 H/16 分辨率) ===
        layers = self.backbone.get_intermediate_layers(
            x_rgb, n=self.interaction_indexes,
            reshape=False, return_class_token=False)
        vit_feats = []
        for feat in layers:
            feat = self._reshape_tokens(feat, H, W)  # [B, embed_dim, H/16, W/16]
            vit_feats.append(feat)

        # === 4x: ViT特征上采样到 H/4, CNN特征对齐到 H/4+128ch ===
        feat_4x_vit = self.proj_4x(vit_feats[1])               # [B, 128, H/16, W/16]
        feat_4x_vit = F.interpolate(                            # → [B, 128, H/4, W/4]
            feat_4x_vit, scale_factor=4,
            mode="bilinear", align_corners=False)
        feat_2x_aligned = self.align_2x_to_4x(feat_2x)         # [B, 128, H/4, W/4]
        feat_4x = self.edge_gate_4x(feat_4x_vit, feat_2x_aligned)  # [B, 128, H/4, W/4]

        # === 8x: ViT特征上采样到 H/8, CNN特征对齐到 H/8+256ch ===
        feat_8x_vit = self.proj_8x(vit_feats[2])               # [B, 256, H/16, W/16]
        feat_8x_vit = F.interpolate(                            # → [B, 256, H/8, W/8]
            feat_8x_vit, scale_factor=2,
            mode="bilinear", align_corners=False)
        feat_4x_aligned = self.align_4x_to_8x(feat_4x)         # [B, 256, H/8, W/8]
        feat_8x = self.edge_gate_8x(feat_8x_vit, feat_4x_aligned)  # [B, 256, H/8, W/8]

        # === 16x: ViT特征已处于 H/16, CNN特征对齐到 H/16+512ch ===
        feat_16x_vit = self.proj_16x(vit_feats[3])             # [B, 512, H/16, W/16]
        feat_8x_aligned = self.align_8x_to_16x(feat_8x)        # [B, 512, H/16, W/16]
        feat_16x = self.edge_gate_16x(feat_16x_vit, feat_8x_aligned)  # [B, 512, H/16, W/16]

        skips = [
            feat_2x,     # [B, 64,  H/2,  W/2]
            feat_4x,     # [B, 128, H/4,  W/4]
            feat_8x,     # [B, 256, H/8,  W/8]
            feat_16x,    # [B, 512, H/16, W/16]
        ]

        return skips


class DinoV3_deeplabv3plus(nn.Module):

    def __init__(
        self,
        model_name="dinounet_b",
        pretrained_path=None,
        classes=1,
    ):
        super().__init__()
        self.classes = classes
        # decoder要求:
        # feat2  : 64
        # feat4  : 128
        # feat8  : 256
        # feat16 : 512
        self.encoder_channels = [64, 128, 256, 512]
        # DINOv3 backbone
        backbone = load_dinov3_model(model_name=model_name, pretrained_path=pretrained_path)

        # Raw DINO Encoder
        self.encoder = RawDINOEncoder(backbone=backbone, interaction_indexes=DINOv3_INTERACTION_INDEXES[model_name], target_channels=self.encoder_channels)

        # 保留你原来的decoder
        self.decoder = DINODeepLabV3PlusDecoder(
            encoder_channels=self.encoder_channels,
            num_classes=classes,
        )

    def forward(self, x):
        original_shape = x.shape[-2:]

        # encoder
        skips = self.encoder(x)

        # decoder
        outputs = self.decoder(skips)
        mask_logits = outputs["mask"]
        edge_logits = outputs["edge"]

        # 上采样回原图
        mask_out = F.interpolate(
            mask_logits,
            size=original_shape,
            mode="bilinear",
            align_corners=False,
        )
        edge_out = F.interpolate(
            edge_logits,
            size=original_shape,
            mode="bilinear",
            align_corners=False,
        )
        return {
            "mask": mask_out,
            "edge": edge_out,
        }
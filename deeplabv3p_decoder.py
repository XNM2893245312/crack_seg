"""
要求encoder输出的特征为
skips = [
    feat_2x,   # 1/2
    feat_4x,   # 1/4
    feat_8x,   # 1/8
    feat_16x   # 1/16
]
"""
import torch.nn as nn
import torch
import os
import torch.nn.functional as F
from typing import List



class ASPP(nn.Module):
    """
    DeepLabV3+ ASPP 模块 (针对裂缝任务调小 dilation rates)
    [修改] 新增全局平均池化分支，提供全局上下文信息以改善对网状裂纹的感知能力
    [修改] 投影层通道从 out_ch*4 改为 out_ch*5 以容纳新增的池化分支
    """

    def __init__(
        self,
        in_ch,
        out_ch=256,
        rates=(2,4,6)
    ):
        super().__init__()

        self.blocks = nn.ModuleList()

        # 分支1: 1x1 卷积 (点特征)
        self.blocks.append(
            nn.Sequential(
                nn.Conv2d(
                    in_ch,
                    out_ch,
                    1,
                    bias=False
                ),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )
        )

        # 分支2-4: 空洞卷积 (多尺度上下文, rates 2/4/6 适配窄裂缝)
        for r in rates:

            self.blocks.append(

                nn.Sequential(

                    nn.Conv2d(
                        in_ch,
                        out_ch,
                        3,
                        padding=r,
                        dilation=r,
                        bias=False
                    ),

                    nn.BatchNorm2d(out_ch),

                    nn.ReLU(inplace=True)
                )
            )

        # [新增] 分支5: 全局平均池化 — 捕获全局上下文，对龟裂/网状裂纹有帮助
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        # [修改] 投影层输入通道: out_ch*4 → out_ch*5 (增加了image_pool分支)
        self.project = nn.Sequential(

            nn.Conv2d(
                out_ch*5,
                out_ch,
                1,
                bias=False
            ),

            nn.BatchNorm2d(out_ch),

            nn.ReLU(inplace=True),

            nn.Dropout2d(0.1),       # [新增] 多尺度融合后 Dropout，抑制过拟合
        )

    def forward(self,x):

        feats=[]

        for blk in self.blocks:

            feats.append(blk(x))

        # [新增] 全局池化分支前向
        img_feat = self.image_pool(x)
        img_feat = F.interpolate(
            img_feat,
            size=x.shape[-2:],
            mode='bilinear',
            align_corners=False
        )
        feats.append(img_feat)

        x=torch.cat(feats,dim=1)

        return self.project(x)

class CoordinateAttention(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super(CoordinateAttention, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.ReLU(inplace=True) # 使用你定义的 nonlin
        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        return x * a_h * a_w

class RefineBlock(nn.Module):
    """
    特征精炼块: 两层3x3卷积 + Dropout2d + 可选CoordinateAttention
    [修改] 新增残差连接: 当 in_ch != out_ch 时用1x1卷积对齐通道，改善梯度流动
    [修改] 新增 Dropout2d: 缓解 decoder 过拟合 (训练log显示 train-val gap > 0.15)
    """

    def __init__(
        self,
        in_ch,
        out_ch,
        use_ca=False,
        dropout=0.1
    ):
        super().__init__()

        layers: List[nn.Module]=[

            nn.Conv2d(
                in_ch,
                out_ch,
                3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_ch),

            nn.ReLU(inplace=True),

            nn.Dropout2d(dropout),       # [新增] 通道级 Dropout，抑制过拟合

            nn.Conv2d(
                out_ch,
                out_ch,
                3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_ch),

            nn.ReLU(inplace=True),

            nn.Dropout2d(dropout),       # [新增]
        ]

        if use_ca:

            layers.append(
                CoordinateAttention(
                    out_ch,
                    out_ch
                )
            )

        self.block=nn.Sequential(*layers)

        # [新增] 残差连接: 通道不匹配时用1x1卷积对齐，否则恒等映射
        self.skip = (
            nn.Conv2d(in_ch, out_ch, 1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self,x):
        # [修改] 加入残差连接，缓解深层梯度消失
        return self.block(x) + self.skip(x)

class DINODeepLabV3PlusDecoder(nn.Module):

    def __init__(
        self,
        encoder_channels,
        num_classes
    ):

        super().__init__()

        c2,c4,c8,c16 = encoder_channels

        #######  ASPP  ############

        self.aspp = ASPP(
            c16,
            256,
            rates=(2,4,6)
        )


        ########  decoder  #######

        self.refine8 = RefineBlock(
            256+c8,
            256
        )

        self.refine4 = RefineBlock(
            256+c4,
            128
        )

        self.refine2 = RefineBlock(
            128+c2,
            64,
            use_ca=True
        )


        ########  mask head  #######
        # [修改] 添加 BatchNorm，提升训练稳定性

        self.mask_head = nn.Sequential(

            nn.Conv2d(
                64,
                32,
                3,
                padding=1,
                bias=False          # [修改] BN前Conv不需要bias
            ),

            nn.BatchNorm2d(32),     # [新增]

            nn.ReLU(inplace=True),

            nn.Conv2d(
                32,
                num_classes,
                1
            )
        )


        #########  edge head  ########
        # [修改] 添加 BatchNorm，与mask_head对称

        self.edge_head = nn.Sequential(

            nn.Conv2d(
                64,
                32,
                3,
                padding=1,
                bias=False          # [修改] BN前Conv不需要bias
            ),

            nn.BatchNorm2d(32),     # [新增]

            nn.ReLU(inplace=True),

            nn.Conv2d(
                32,
                1,
                1
            )
        )

    def forward(
        self,
        skips
    ):

        feat2,feat4,feat8,feat16 = skips


        #########  ASPP  ########

        x=self.aspp(feat16)


        # 1/16 -> 1/8

        x=F.interpolate(
            x,
            size=feat8.shape[-2:],
            mode='bilinear',
            align_corners=False
        )

        x=torch.cat(
            [x,feat8],
            dim=1
        )

        x=self.refine8(x)


        # 1/8 -> 1/4

        x=F.interpolate(
            x,
            size=feat4.shape[-2:],
            mode='bilinear',
            align_corners=False
        )

        x=torch.cat(
            [x,feat4],
            dim=1
        )

        x=self.refine4(x)


        # 1/4 -> 1/2

        x=F.interpolate(
            x,
            size=feat2.shape[-2:],
            mode='bilinear',
            align_corners=False
        )

        x=torch.cat(
            [x,feat2],
            dim=1
        )

        x=self.refine2(x)


        # heads — 输出1/2分辨率特征，由 model.py 统一上采样至原图
        # [修改] 移除decoder内部最终上采样，避免与 model.py 中的 F.interpolate 重复
        #        统一由 model.py 根据输入尺寸动态调整输出分辨率

        mask=self.mask_head(x)

        edge=self.edge_head(x)

        return {
            "mask":mask,
            "edge":edge
        }
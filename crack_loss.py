"""Binary crack segmentation loss. Compute reductions and morphology in FP32."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def erode(x: Tensor) -> Tensor:
    return -F.max_pool2d(-x, 3, stride=1, padding=1)


def soft_skeleton(x: Tensor, steps: int = 8) -> Tensor:
    skeleton = torch.zeros_like(x)
    for _ in range(steps):
        core = torch.minimum(
            -F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1))
        )
        opened = F.max_pool2d(core, 3, 1, 1)
        delta = F.relu(x - opened)
        skeleton = skeleton + (1 - skeleton) * delta
        x = core
    return skeleton


def soft_cldice_loss(p: Tensor, y: Tensor) -> Tensor:
    sp, sy = soft_skeleton(p), soft_skeleton(y)
    dims = (1, 2, 3)
    precision = ((sp * y).sum(dims) + 1e-6) / (sp.sum(dims) + 1e-6)
    recall = ((sy * p).sum(dims) + 1e-6) / (sy.sum(dims) + 1e-6)
    score = 2 * precision * recall / (precision + recall + 1e-6)
    return ((1 - score) * (y.sum(dims) > 0)).mean()


class CrackLoss(nn.Module):
    def __init__(self, edge_weight: float = 0.4, topo_weight: float = 0.0):
        super().__init__()
        self.edge_weight = edge_weight
        self.topo_weight = topo_weight

    def forward(self, output: dict[str, Tensor], target: Tensor) -> Tensor:
        logits, target = output["mask"].float(), target.float()
        prob = logits.sigmoid()
        tp = (prob * target).flatten(1).sum(1)
        fp = (prob * (1 - target)).flatten(1).sum(1)
        fn = ((1 - prob) * target).flatten(1).sum(1)
        positive = (target.flatten(1).sum(1) > 0).float()
        tversky = 1 - (tp + 1e-6) / (tp + 0.4 * fp + 0.6 * fn + 1e-6)
        loss = F.binary_cross_entropy_with_logits(logits, target) + (tversky * positive).mean()
        boundary = F.max_pool2d(target, 3, 1, 1) - erode(target)
        loss = loss + self.edge_weight * F.binary_cross_entropy_with_logits(
            output["edge"].float(), boundary
        )
        if self.topo_weight:
            loss = loss + self.topo_weight * soft_cldice_loss(prob, target)
        return loss

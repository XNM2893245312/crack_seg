"""CPU regression checks without downloaded weights or a dataset."""

import unittest

import numpy as np
import torch
from torch import nn

from acmf_model import ACMF, FUSIONS
from crack_loss import CrackLoss, soft_skeleton
from decoders import DECODERS
from validate import Metrics


class TinyBackbone(nn.Module):
    n_blocks = 24
    embed_dim = 16

    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, self.embed_dim, 16, stride=16)

    def get_intermediate_layers(self, x, *, n, reshape, norm):
        y = self.proj(x)
        return tuple(y.roll(i, dims=1) for i in n)


class TestACMF(unittest.TestCase):
    def test_fusion_and_decoder(self):
        torch.manual_seed(4)
        x = torch.randn(2, 3, 32, 48)
        y = torch.zeros(2, 1, 32, 48)
        y[0, :, 5:23, 7] = 1
        self.assertTrue(torch.equal(soft_skeleton(y), y))
        for fusion in FUSIONS:
            for decoder in DECODERS:
                with self.subTest(fusion=fusion, decoder=decoder):
                    backbone = TinyBackbone()
                    before = backbone.proj.weight.detach().clone()
                    model = ACMF(backbone, decoder, fusion, aligned_dim=32, hidden=16).train()
                    self.assertFalse(backbone.training)
                    out = model(x, return_weights=True)
                    self.assertEqual(out["mask"].shape, y.shape)
                    self.assertEqual(out["edge"].shape, y.shape)
                    weights = out["weights"]
                    torch.testing.assert_close(weights.sum(1), torch.ones_like(weights[:, 0]))
                    if fusion == "acmf":
                        self.assertLess(weights.max().item(), 0.5)
                    CrackLoss(topo_weight=0.1)(out, y).backward()
                    for p in model.parameters():
                        if p.requires_grad:
                            self.assertTrue(torch.isfinite(p.grad).all())
                    self.assertIsNone(backbone.proj.weight.grad)
                    self.assertTrue(torch.equal(before, backbone.proj.weight))

    def test_sobel_sampling(self):
        model = ACMF(TinyBackbone())
        samples = []
        model.fusion.edge.project.register_forward_pre_hook(lambda m, x: samples.append(x[0]))
        image = torch.zeros(16, 3, 64, 64)
        for i in range(16):
            image[i, :, 8:56, 16 + i] = 1
        model.fusion.edge(image, (4, 4))
        self.assertTrue((samples[0].amax((1, 2, 3)) > 0).all())

    def test_metrics(self):
        empty = np.zeros((32, 32), dtype=bool)
        line = np.eye(32, dtype=bool)
        m = Metrics()
        for pred, true in [(empty, line), (line, empty), (empty, empty)]:
            m.update(pred, true, True)
        self.assertIsNone(m.report(True)["hd95_px"])
        m.update(line, line, True)
        result = m.report(True)
        for key in ("cldice", "miss_rate", "false_alarm_rate", "f1"):
            self.assertAlmostEqual(result[key], 0.5)
        self.assertEqual(result["hd95_count"], 1)
        self.assertEqual(result["hd95_px"], 0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()

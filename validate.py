"""Evaluate the saved configuration on validation or held-out test images."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage
from skimage.morphology import skeletonize
from torch.utils.data import DataLoader
from tqdm import tqdm

from acmf_model import acmf
from crack_data import CrackDataset
from crack_loss import CrackLoss


def hd95(pred: np.ndarray, true: np.ndarray) -> float:
    """95th percentile of pooled bidirectional surface distances in pixels."""
    a = pred ^ ndimage.binary_erosion(pred)
    b = true ^ ndimage.binary_erosion(true)
    distances = np.concatenate(
        [ndimage.distance_transform_edt(~b)[a], ndimage.distance_transform_edt(~a)[b]]
    )
    return float(np.percentile(distances, 95))


def cldice(pred: np.ndarray, true: np.ndarray) -> float:
    sp, st = skeletonize(pred), skeletonize(true)
    precision = (sp & true).sum() / max(int(sp.sum()), 1)
    recall = (st & pred).sum() / max(int(st.sum()), 1)
    return float(2 * precision * recall / max(precision + recall, 1e-8))


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


class Metrics:
    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0
        self.positive = self.negative = self.missed = self.false_alarm = 0
        self.cl_sum = 0.0
        self.distances = []

    def update(self, pred: np.ndarray, true: np.ndarray, geometry: bool):
        tp = int((pred & true).sum())
        p, t = int(pred.sum()), int(true.sum())
        self.tp += tp
        self.fp += p - tp
        self.fn += t - tp
        self.tn += pred.size - p - t + tp
        if not t:
            self.negative += 1
            self.false_alarm += int(p > 0)
            return
        self.positive += 1
        self.missed += int(tp == 0)
        if p and geometry:
            self.cl_sum += cldice(pred, true)
            self.distances.append(hd95(pred, true))

    def report(self, geometry: bool) -> dict:
        tp, tn, fp, fn = self.tp, self.tn, self.fp, self.fn
        iou = tp / max(tp + fp + fn, 1)
        bg = tn / max(tn + fp + fn, 1)
        scores = {
            "iou": iou,
            "miou": (iou + bg) / 2,
            "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "accuracy": (tp + tn) / (tp + tn + fp + fn),
            "positive_images": self.positive,
            "negative_images": self.negative,
            "miss_rate": ratio(self.missed, self.positive),
            "false_alarm_rate": ratio(self.false_alarm, self.negative),
        }
        if geometry:
            scores.update(
                cldice=ratio(self.cl_sum, self.positive),
                hd95_px=ratio(sum(self.distances), len(self.distances)),
                hd95_count=len(self.distances),
            )
        return scores


def precision_context(device, amp):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp)


@torch.no_grad()
def evaluate(
    model,
    loader,
    loss_fn,
    device,
    *,
    amp=False,
    threshold=0.5,
    tta=False,
    geometry=True,
    output_dir=None,
):
    model.eval()
    metrics = Metrics()
    loss_sum = 0.0
    for images, targets, names in tqdm(loader, desc="Evaluate", leave=False):
        images, targets = images.to(device), targets.to(device)
        with precision_context(device, amp):
            outputs = model(images)
            if tta:
                flipped = model(images.flip(-1))
                outputs = {
                    k: (v.float() + flipped[k].flip(-1).float()) / 2 for k, v in outputs.items()
                }
        loss_sum += loss_fn(outputs, targets).item() * len(images)
        masks = (outputs["mask"].float().sigmoid() > threshold).cpu().numpy()
        for pred, true, name in zip(masks[:, 0], targets[:, 0].bool().cpu().numpy(), names):
            metrics.update(pred, true, geometry)
            if output_dir is not None:
                path = (output_dir / name).with_suffix(".png")
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imencode(".png", pred.astype(np.uint8) * 255)[1].tofile(path)
    return {"loss": loss_sum / len(loader.dataset), **metrics.report(geometry)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--save-masks", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = acmf(backbone_weights_path=args.weights or cfg["weights"], **cfg["model"])
    model.fusion.load_state_dict(ckpt["fusion"])
    model.decoder.load_state_dict(ckpt["decoder"])
    model.to(device)
    paths = [Path(p) for p in ckpt["splits"][args.split]]
    dataset = CrackDataset(args.data or Path(cfg["data"]), paths, cfg["size"])
    loader = DataLoader(
        dataset, batch_size=args.batch_size or cfg["batch_size"], num_workers=args.workers
    )
    tag = f"{args.checkpoint.stem}_{args.split}_t{args.threshold:g}" + ("_tta" if args.tta else "")
    out = args.output or args.checkpoint.parent / tag
    out.mkdir(parents=True, exist_ok=True)
    amp = cfg["amp"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    scores = evaluate(
        model,
        loader,
        CrackLoss(**cfg["loss"]),
        device,
        amp=amp,
        threshold=args.threshold,
        tta=args.tta,
        output_dir=out / "masks" if args.save_masks else None,
    )
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "epoch": ckpt["epoch"],
        "split": args.split,
        "threshold": args.threshold,
        "tta": args.tta,
        "size": cfg["size"],
        "images": len(dataset),
        "metrics": scores,
    }
    report = json.dumps(result, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

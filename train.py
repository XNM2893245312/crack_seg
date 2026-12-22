"""Train an ACMF segmentation head on a frozen local DINOv3 backbone."""

import argparse
import json
import math
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from acmf_model import BACKBONES, FUSIONS, acmf
from crack_data import DEFAULT_DATA, ROOT, CrackDataset, read_split
from crack_loss import CrackLoss
from decoders import DECODERS
from validate import evaluate, precision_context


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Official DINOv3 backbone .pth")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--manifest", type=Path, help="Split CSV from make_split.py")
    split.add_argument("--folders", action="store_true", help="Use existing train/val folders")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--resume", type=Path, help="Resume last.pt with its saved configuration")
    parser.add_argument("--backbone", choices=BACKBONES, default="dinov3_vitb16")
    parser.add_argument("--decoder", choices=DECODERS, default="subpixel")
    parser.add_argument("--fusion", choices=FUSIONS, default="acmf")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--fusion-lr", type=float, default=5e-5)
    parser.add_argument("--decoder-lr", type=float, default=2e-4)
    parser.add_argument("--edge-weight", type=float, default=0.4)
    parser.add_argument("--topo-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.folders and args.manifest is None and args.data == DEFAULT_DATA:
        args.manifest = ROOT / "grouped.csv"
    if not args.resume and not args.weights:
        parser.error("Provide --weights for a new run or --resume for an existing run.")
    if min(args.batch_size, args.accum, args.epochs) < 1:
        parser.error("Batch size, accumulation steps and epochs must be positive.")
    return args


def make_config(args):
    return {
        "weights": str(args.weights.resolve()),
        "data": str(args.data.resolve()),
        "manifest": str(args.manifest.resolve()) if args.manifest else None,
        "model": {
            "backbone_name": args.backbone,
            "decoder_type": args.decoder,
            "fusion": args.fusion,
            "hidden": args.hidden,
        },
        "loss": {"edge_weight": args.edge_weight, "topo_weight": args.topo_weight},
        "batch_size": args.batch_size,
        "accum": args.accum,
        "size": args.size,
        "epochs": args.epochs,
        "patience": args.patience,
        "warmup": args.warmup,
        "lr": [args.fusion_lr, args.decoder_lr],
        "seed": args.seed,
        "amp": not args.fp32
        and torch.device(args.device).type == "cuda"
        and torch.cuda.is_bf16_supported(),
    }


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def lr_factor(epoch, epochs, warmup):
    warmup = min(warmup, epochs - 1)
    if epoch <= warmup:
        return 0.1 + 0.9 * (epoch - 1) / (warmup - 1) if warmup > 1 else 1.0
    progress = (epoch - warmup - 1) / max(epochs - warmup - 1, 1)
    return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2


def train_epoch(model, loader, optimizer, criterion, device, accum, amp):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    samples = 0
    params = [p for group in optimizer.param_groups for p in group["params"]]
    for step, (images, masks, _) in enumerate(tqdm(loader, desc="Train", leave=False), 1):
        images, masks = images.to(device), masks.to(device)
        with precision_context(device, amp):
            outputs = model(images)
        loss = criterion(outputs, masks)
        (loss * len(images)).backward()
        samples += len(images)
        loss_sum += loss.item() * len(images)
        if step % accum == 0 or step == len(loader):
            # Normalize the last partial group by its actual number of samples.
            for p in params:
                p.grad.div_(samples)
            torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            samples = 0
    return loss_sum / len(loader.dataset)


def new_run(args):
    cfg = make_config(args)
    names = ["train", "val"]
    if args.manifest or (args.data / "test" / "images").is_dir():
        names.append("test")
    splits = {s: [p.as_posix() for p in read_split(args.data, s, args.manifest)] for s in names}
    print("Split source:", args.manifest or args.data)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run = args.output / f"{args.fusion}_{args.decoder}_s{args.seed}_{stamp}"
    return cfg, splits, run


def make_loaders(cfg, splits, workers, device, generator):
    loaders = {}
    for split in ("train", "val"):
        ds = CrackDataset(
            Path(cfg["data"]),
            [Path(p) for p in splits[split]],
            cfg["size"],
            training=split == "train",
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=cfg["batch_size"],
            shuffle=split == "train",
            num_workers=workers,
            generator=generator,
            pin_memory=device.type == "cuda",
        )
    return loaders


def main():
    args = parse_args()
    device = torch.device(args.device)
    cv2.setNumThreads(1)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        cfg, splits = state["config"], state["splits"]
        run = args.resume.parent
    else:
        cfg, splits, run = new_run(args)

    seed_all(cfg["seed"])
    model = acmf(backbone_weights_path=cfg["weights"], **cfg["model"]).to(device)
    criterion = CrackLoss(**cfg["loss"])
    optimizer = torch.optim.AdamW(
        [
            {"params": model.fusion.parameters(), "lr": cfg["lr"][0]},
            {"params": model.decoder.parameters(), "lr": cfg["lr"][1]},
        ],
        weight_decay=1e-4,
    )
    start, best, stale = 1, -1.0, 0
    if args.resume:
        model.fusion.load_state_dict(state["fusion"])
        model.decoder.load_state_dict(state["decoder"])
        optimizer.load_state_dict(state["optimizer"])
        start, best, stale = state["epoch"] + 1, state["best_iou"], state["stale"]

    generator = torch.Generator()
    loaders = make_loaders(cfg, splits, args.workers, device, generator)
    if not args.resume:
        run.mkdir(parents=True)
        (run / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        (run / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    print(f"Run: {run}", flush=True)
    print("Trainable:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    amp = cfg["amp"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(start, cfg["epochs"] + 1):
        seed_all(cfg["seed"] + epoch)
        generator.manual_seed(cfg["seed"] + epoch)
        factor = lr_factor(epoch, cfg["epochs"], cfg["warmup"])
        rates = [base * factor for base in cfg["lr"]]
        for group, lr in zip(optimizer.param_groups, rates):
            group["lr"] = lr
        loss = train_epoch(model, loaders["train"], optimizer, criterion, device, cfg["accum"], amp)
        val = evaluate(model, loaders["val"], criterion, device, amp=amp, geometry=False)
        improved = val["iou"] > best
        best = max(best, val["iou"])
        stale = 0 if improved else stale + 1
        record = {"epoch": epoch, "train_loss": loss, "lr": rates, "val": val, "best_iou": best}
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        with (run / "history.jsonl").open("a", encoding="utf-8") as log:
            log.write(line + "\n")
        checkpoint = {
            "epoch": epoch,
            "config": cfg,
            "splits": splits,
            "fusion": model.fusion.state_dict(),
            "decoder": model.decoder.state_dict(),
            "best_iou": best,
            "stale": stale,
        }
        if improved:
            torch.save(checkpoint, run / "best.pt")
        torch.save({**checkpoint, "optimizer": optimizer.state_dict()}, run / "last.tmp")
        (run / "last.tmp").replace(run / "last.pt")
        if stale >= cfg["patience"] > 0:
            break


if __name__ == "__main__":
    main()

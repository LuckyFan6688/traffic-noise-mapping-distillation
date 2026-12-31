"""Explicit training entry point. No training or downloads on import."""

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import CATALOG, load_json, save_json
from .data import Tiles, fit, read_manifest
from .losses import center_crop, masked_mse_loss, objective
from .models import build, frozen


@torch.inference_mode()
def validate(model, loader, device, center):
    model.eval()
    total = 0.0
    for x, y, mask in loader:
        pred = model(x.to(device))
        total += masked_mse_loss(
            center_crop(pred, center),
            center_crop(y.to(device), center),
            center_crop(mask.to(device), center),
        ).item()
    return total / len(loader)


def train(args):
    cfg = CATALOG[args.experiment]
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    amp = cfg["amp"]
    device = torch.device(args.device)
    if amp and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("Optimized training requires CUDA with BF16 support")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = amp
    torch.backends.cudnn.allow_tf32 = not amp
    torch.backends.cuda.matmul.allow_tf32 = False
    records = read_manifest(args.manifest, "train")
    validation = read_manifest(args.manifest, "validation")
    if (len(records), len(validation)) != (9775, 489):
        raise ValueError(
            "Study training requires the augmented source set and full source validation"
        )
    teacher = None
    if cfg["teacher"]:
        if not args.teacher or not args.teacher_stats:
            raise ValueError("Provide the EBUC-7-OPT checkpoint and matching fitted statistics")
        input_cfg = CATALOG[cfg["teacher"]]
        teacher = frozen(input_cfg, args.teacher, device)
        stats = load_json(args.teacher_stats)
        if stats.get("experiment") != "EBUC-7-OPT":
            raise ValueError("Expected EBUC-7-OPT training statistics")
    else:
        input_cfg = cfg
        stats = fit(records, cfg["standardize_aux"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    save_json(
        out / "stats.json",
        dict(stats, experiment=args.experiment, aux=stats["aux"] if cfg["standardize_aux"] else {}),
    )
    dataset = Tiles(records, input_cfg, stats)
    val_loader = DataLoader(Tiles(validation, cfg, stats), batch_size=1, shuffle=False)
    model = build(cfg, imagenet=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    settings = cfg["scheduler_settings"]
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", **settings)
        if settings
        else None
    )
    best, stale, history = math.inf, 0, []
    for epoch in range(cfg["epochs"]):
        model.train()
        if amp:
            generator = torch.Generator().manual_seed(seed + epoch)
            order = torch.randperm(len(dataset), generator=generator).tolist()
            loader = DataLoader(
                dataset,
                batch_size=cfg["batch_size"],
                sampler=order,
                generator=torch.Generator().manual_seed(seed),
            )
        else:
            loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)
        for batch in loader:
            x, y, mask = (value.to(device) for value in batch)
            optimizer.zero_grad(set_to_none=True)
            loss, *_ = objective(model, x, y, mask, cfg, teacher, amp=amp)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite training objective")
            loss.backward()
            optimizer.step()
        score = validate(model, val_loader, device, cfg["center_size"])
        if not math.isfinite(score):
            raise ArithmeticError("Nonfinite validation loss")
        history.append(
            {"epoch": epoch + 1, "validation_mse": score, "lr": optimizer.param_groups[0]["lr"]}
        )
        if scheduler:
            scheduler.step(score)
        if score < best:
            best, stale = score, 0
            torch.save(model.state_dict(), out / "best.pth")
        else:
            stale += 1
        save_json(out / "history.json", history)
        if stale >= cfg["patience"]:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=CATALOG)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--teacher")
    parser.add_argument("--teacher-stats")
    parser.add_argument(
        "--allow-imagenet",
        required=True,
        action="store_true",
        help="Explicitly allow ImageNet encoder initialization, which can download weights",
    )
    train(parser.parse_args())


if __name__ == "__main__":
    main()

"""Run independent inference, historical validation or the common-support evaluation."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image
from skimage.transform import resize

from . import CATALOG, load_json, save_json
from .alignment import reference
from .data import CORE, bilinear_label, denormalize, limits, read_input, read_manifest
from .metrics import FIELDS, metrics, totals
from .models import frozen

THRESHOLDS = ((20, 50), (10, 50), (30, 50), (20, 40), (20, 75))


def historical(row, prediction, validation_range):
    """Replay both interpolations of the archived GeoTIFF path in memory."""
    with rasterio.open(row["img"]) as src:
        shape = src.shape
    native = resize(prediction, shape, order=1, preserve_range=True, anti_aliasing=True).astype(
        np.float32
    )
    pred = np.asarray(Image.fromarray(native).resize((256, 256), Image.Resampling.BILINEAR))[CORE]
    label = bilinear_label(row["noise"])
    lo, hi = map(np.float32, validation_range)
    ref = (np.clip((label - lo) / max(hi - lo, 1e-6), 0, 1) * (hi - lo) + lo)[CORE]
    return ref, pred, (label[CORE] > -9999) & np.isfinite(ref) & np.isfinite(pred)


def write_prediction(path, row, pred):
    with rasterio.open(row["img"]) as ds:
        t = ds.transform * rasterio.Affine.scale(ds.width / 256, ds.height / 256)
        t = t * rasterio.Affine.translation(64, 64)
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=128,
            width=128,
            count=1,
            dtype="float32",
            crs=ds.crs,
            transform=t,
        ) as dest:
            dest.write(pred[CORE], 1)


@torch.inference_mode()
def predict(model, config, rows, stats, device):
    x = torch.stack([read_input(r, config, stats) for r in rows])
    scores = model(x.to(device))
    if scores.shape != (len(rows), 1, 256, 256) or not torch.isfinite(scores).all():
        raise ValueError("Invalid model output")
    return denormalize(scores[:, 0].cpu().numpy(), stats)


def run(args):
    if args.mode == "archive" and args.split != "validation":
        raise ValueError("Archive mode is limited to source validation")
    if args.mode == "strict" and args.split not in ("validation", "external"):
        raise ValueError("Strict mode requires a labeled evaluation cohort")
    records = read_manifest(args.manifest, args.split)
    validation_range = limits(records) if args.mode == "archive" else None
    config = CATALOG[args.experiment]
    stats = load_json(args.stats)
    if stats.get("experiment", args.experiment) != args.experiment:
        raise ValueError("Mismatched training statistics")
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = args.mode == "archive" and config["tf32_cudnn"]
    model = frozen(config, args.weights, device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    accum = defaultdict(lambda: np.zeros(len(FIELDS), dtype=np.float64))
    samples = []
    batch = 1 if args.mode == "archive" else args.batch
    if batch < 1:
        raise ValueError("Batch must be positive")
    for start in range(0, len(records), batch):
        rows = records[start : start + batch]
        predictions = predict(model, config, rows, stats, device)
        for j, (row, full) in enumerate(zip(rows, predictions)):
            if args.mode == "predict":
                write_prediction(out / f"prediction_{start + j:06d}.tif", row, full)
                continue
            if args.mode == "archive":
                ref, pred, mask = historical(row, full, validation_range)
            else:
                ref, mask, t, distance = reference(row)
                pred = full[CORE]
            sums = totals(ref, pred, mask)
            groups = [row["city"], "pooled"]
            if args.mode == "strict" and args.split == "validation" and row.get("disjoint") == "1":
                groups.extend(["disjoint", "disjoint/" + row["city"]])
            item = dict(
                model=args.experiment,
                city=row["city"],
                sample_id=row["key"],
                **dict(zip(FIELDS, sums)),
                **{k: v for k, v in metrics(sums).items() if k != "valid_pixels"},
            )
            for group in groups:
                accum[group] += sums
            if args.mode == "strict":
                item["center_x"], item["center_y"] = t * (64, 64)
                if not np.isfinite(distance[mask]).all():
                    raise ValueError("Missing distance at a valid pixel")
                for low, high in THRESHOLDS:
                    zones = np.where(distance <= low, 0, np.where(distance <= high, 1, 2))
                    for zone in range(3):
                        part = totals(ref, pred, mask & (zones == zone))
                        for group in groups[:2]:
                            accum[f"{group}/road_{low}_{high}/zone{zone}"] += part
                        if (low, high) == THRESHOLDS[0]:
                            item[f"n{zone}"], item[f"sa{zone}"] = part[:2]
            samples.append(item)
    if samples:
        with (out / "samples.csv").open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
            writer.writeheader()
            writer.writerows(samples)
        save_json(
            out / "metrics.json",
            {
                "experiment": args.experiment,
                "protocol": args.mode,
                "split": args.split,
                "groups": {key: metrics(s) for key, s in accum.items()},
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("predict", "archive", "strict"))
    parser.add_argument("experiment", choices=CATALOG)
    parser.add_argument("--split", required=True, choices=("predict", "validation", "external"))
    for key in ("manifest", "stats", "weights", "out"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

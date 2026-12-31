"""Private manifest, historical array reads and training-only fitted statistics."""

import csv
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image

AUX = ("building_height", "road_distance", "road_mask", "road_width")
CONTINUOUS = ("building_height", "road_distance", "road_width")
LAYERS = ("img", *AUX, "noise")
CORE = np.s_[64:192, 64:192]
SOURCE = ("Tianjin", "Shijiazhuang")


def read_manifest(path, split):
    path = Path(path)
    seen, selected = set(), []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] not in ("train", "validation", "external", "predict"):
                raise ValueError("Unknown partition")
            if row["split"] in ("train", "validation") and row["city"] not in SOURCE:
                raise ValueError("Source fitting and validation exclude Beijing")
            if row["split"] == "external" and row["city"] != "Beijing":
                raise ValueError("External evaluation is reserved for Beijing")
            key = row["city"], row["key"]
            if key in seen:
                raise ValueError("Duplicate tile key within a city")
            seen.add(key)
            if row["split"] == split:
                for channel in LAYERS:
                    if row.get(channel):
                        row[channel] = (path.parent / row[channel]).resolve()
                selected.append(row)
    if not selected:
        raise ValueError(f"No rows for {split}")
    return selected


def band(path):
    with rasterio.open(path) as ds:
        return ds.read(1, out_shape=(256, 256)).astype(np.float32)


def read_input(row, config, stats):
    with rasterio.open(row["img"]) as ds:
        if ds.count != 3:
            raise ValueError("Expected three RGB bands")
        rgb = ds.read(out_shape=(3, 256, 256)).astype(np.float32) / 255.0
    pieces = [rgb]
    for name in config["channels"][3:]:
        x = np.nan_to_num(band(row[name]), nan=0)
        if config["standardize_aux"] and name in CONTINUOUS:
            values = stats["aux"][name]
            x = (x - np.float32(values["mean"])) / np.float32(values["std"] + 1e-6)
        pieces.append(x[None])
    data = np.concatenate(pieces)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite input")
    return torch.from_numpy(data)


def bilinear_label(path):
    with rasterio.open(path) as ds:
        label = ds.read(1).astype(np.float32)
    label[label <= -9999] = np.nan
    return np.asarray(Image.fromarray(label).resize((256, 256), Image.Resampling.BILINEAR))


def limits(records):
    lo, hi = np.inf, -np.inf
    for row in records:
        label = bilinear_label(row["noise"])
        if np.isfinite(label).any():
            lo = min(lo, np.nanmin(label))
            hi = max(hi, np.nanmax(label))
    if not np.isfinite([lo, hi]).all() or hi <= lo:
        raise ValueError("Invalid label limits")
    return float(lo), float(hi)


def fit(records, standardize):
    if any(r["split"] != "train" or r["city"] not in SOURCE for r in records):
        raise ValueError("Only source training data can be used to fit normalization")
    lo, hi = limits(records)
    stats = {"label_min": lo, "label_max": hi, "aux": {}}
    if standardize:
        for name in CONTINUOUS:
            count, total, squared = 0, 0.0, 0.0
            for row in records:
                x = band(row[name])
                v = x[np.isfinite(x)].astype(np.float64)
                count += v.size
                total += v.sum()
                squared += np.square(v).sum()
            if not count:
                raise ValueError("No finite auxiliary values")
            mean = total / count
            std = np.sqrt(max(0.0, squared / count - mean**2))
            stats["aux"][name] = {"mean": float(mean), "std": float(std)}
    return stats


def denormalize(pred, stats):
    lo, hi = stats["label_min"], stats["label_max"]
    if not np.isfinite([lo, hi]).all() or lo >= hi:
        raise ValueError("Invalid training scale")
    return pred * (hi - lo) + lo


class Tiles(torch.utils.data.Dataset):
    def __init__(self, records, config, stats):
        self.records, self.config, self.stats = records, config, stats

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        x = read_input(row, self.config, self.stats)
        y = band(row["noise"])
        valid = y > -9999
        lo, hi = self.stats["label_min"], self.stats["label_max"]
        y = np.clip((y - lo) / max(hi - lo, 1e-6), 0, 1)
        y[~valid] = 0
        return x, torch.from_numpy(y[None]), torch.from_numpy(valid[None].astype(np.float32))

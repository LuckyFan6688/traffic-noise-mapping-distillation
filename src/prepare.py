"""Cut native grids, apply a private block layout, audit overlap and augment training tiles."""

import argparse
import csv
import math
import random
from pathlib import Path

import numpy as np
import rasterio
import shapely
from PIL import Image, ImageEnhance
from rasterio.mask import mask
from scipy.ndimage import distance_transform_edt
from shapely.geometry import box

from . import load_json, save_json
from .data import LAYERS, SOURCE


def rasterize_priors(buildings, roads, transform, shape, *, all_touched):
    """Burn corrected (geometry, height_m) and (centerline, width_m) pairs in UTM."""
    from rasterio.features import rasterize

    def burn(features):
        items = sorted(features, key=lambda pair: pair[1])
        return (
            rasterize(
                items,
                out_shape=shape,
                transform=transform,
                fill=0,
                dtype="float32",
                all_touched=all_touched,
            )
            if items
            else np.zeros(shape, np.float32)
        )

    height = burn((g, h) for g, h in buildings if np.isfinite(h) and h > 0)
    width = burn((g.buffer(w / 2, cap_style=2), w) for g, w in roads if np.isfinite(w) and w > 0)
    road = width > 0
    if not road.any():
        raise ValueError("Compute road distance on the full city grid before cropping")
    distance = distance_transform_edt(~road, sampling=(abs(transform.e), abs(transform.a)))
    return {
        "building_height": height,
        "road_width": width,
        "road_mask": road.astype(np.uint8),
        "road_distance": distance.astype(np.float32),
    }


def block(x, y):
    return math.floor(x / 3000), math.floor(y / 3000)


def audit(records):
    """Use the full original input footprints. Boundary touches are excluded from the subset."""
    result = {}
    for city in SOURCE:
        local = [r for r in records if r["city"] == city]
        train = [r["footprint"] for r in local if r["split"] == "train"]
        val = [r for r in local if r["split"] == "validation"]
        if not train or not val:
            raise ValueError("Both source partitions are required per city")
        tree = shapely.STRtree(train)
        pairs, affected, disjoint, touch = 0, 0, 0, 0
        for row in val:
            b = row["footprint"]
            hit = tree.query(b, predicate="intersects")
            count = sum(b.intersection(train[j]).area > 0 for j in hit)
            pairs += count
            affected += int(count > 0)
            touch += len(hit) - count
            row["disjoint"] = int(len(hit) == 0 and b.distance(train[tree.nearest(b)]) > 0)
            disjoint += row["disjoint"]
        shared = shapely.union_all(train).intersection(
            shapely.union_all([r["footprint"] for r in val])
        )
        result[city] = {
            "train": len(train),
            "validation": len(val),
            "positive_pairs": pairs,
            "affected": affected,
            "touch_pairs": touch,
            "strictly_disjoint": disjoint,
            "unique_shared_m2": shared.area,
        }
    return result


def color(image, rng):
    img = Image.fromarray(np.moveaxis(image.astype(np.uint8), 0, -1))
    effects = [
        op
        for op in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color)
        if rng.random() < 0.8
    ]
    for op in effects:
        img = op(img).enhance(rng.uniform(0.7, 1.3))
    return np.moveaxis(np.asarray(img), -1, 0)


def variants(rng, training):
    ops = [(False, False, 0)]
    if training:
        for _ in range(4):
            ops.append(
                (
                    rng.random() < 0.5,
                    rng.random() < 0.5,
                    rng.choice([1, 2, 3]) if rng.random() < 0.3 else 0,
                )
            )
    picks = set(rng.sample(range(5), rng.randint(1, 3))) if training else set()
    return ops, picks


def transform_array(arr, op):
    horizontal, vertical, turns = op
    if horizontal:
        arr = arr[..., ::-1]
    if vertical:
        arr = arr[:, ::-1, :]
    return np.rot90(arr, turns, axes=(-2, -1))


def write_tile(path, array, profile):
    profile.update(
        driver="GTiff",
        count=len(array),
        height=array.shape[1],
        width=array.shape[2],
        dtype=array.dtype,
        compress="deflate",
    )
    with rasterio.open(path, "w", **profile) as dest:
        dest.write(array)


def prepare(config, out):
    settings = load_json(config)
    folder = Path(config).resolve().parent
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)

    def read(key):
        with (folder / settings[key]).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    validation = {(r["city"], int(r["east"]), int(r["north"])) for r in read("validation_blocks")}
    rng = random.Random(settings.get("augmentation_seed"))
    records = []
    for index, cell in enumerate(read("centers")):
        city = cell["city"]
        if city not in (*SOURCE, "Beijing"):
            raise ValueError("Unknown city")
        x, y = float(cell["x"]), float(cell["y"])
        split = (
            "external"
            if city == "Beijing"
            else ("validation" if (city, *block(x, y)) in validation else "train")
        )
        record = {"city": city, "split": split, "key": str(index), "disjoint": ""}
        geom = box(x - 500, y - 500, x + 500, y + 500)
        footprints = []
        for name in LAYERS:
            file = folder / settings["rasters"][city][name]
            with rasterio.open(file) as ds:
                if ds.crs is None or ds.crs.to_epsg() != 32650:
                    raise ValueError("Pre-register all source mosaics to EPSG:32650")
                arr, t = mask(ds, [geom], crop=True, all_touched=True, nodata=ds.nodata)
                if name != "noise":
                    footprints.append(box(*rasterio.transform.array_bounds(*arr.shape[-2:], t)))
                path = out / f"native_{index}_{name}.tif"
                write_tile(path, arr, {"crs": ds.crs, "transform": t, "nodata": ds.nodata})
                record[name] = path.name
        record["footprint"] = shapely.union_all(footprints)
        records.append(record)
    save_json(out / "overlap.json", audit(records))
    with (out / "tiles.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["city", "key", "split", "disjoint", *LAYERS])
        writer.writeheader()
        for row in records:
            row.pop("footprint")
            if row["split"] != "train":
                writer.writerow(row)
                continue
            operations, picks = variants(rng, True)
            for j, op in enumerate(operations):
                aug = dict(row, key=f"{row['key']}_{j}")
                for name in LAYERS:
                    with rasterio.open(out / row[name]) as ds:
                        arr = transform_array(ds.read(), op)
                        if name == "img" and j in picks:
                            arr = color(arr, rng)
                        dest = out / f"{aug['key']}_{name}.tif"
                        write_tile(dest, arr, ds.profile.copy())
                        aug[name] = dest.name
                writer.writerow(aug)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    prepare(args.config, args.out)

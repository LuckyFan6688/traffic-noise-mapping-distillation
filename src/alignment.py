"""Geographic alignment on the RGB prediction grid."""

import numpy as np

SIZE = 256


def bilinear_reference(values, valid, source, target):
    """Use only finitely supported bilinear interpolants at model pixel centers."""
    idx = np.arange(SIZE) + 0.5
    (xx, yy) = target * np.meshgrid(idx, idx)
    (xx, yy) = ~source * (xx, yy)
    xx -= 0.5
    yy -= 0.5
    cols = np.floor(xx).astype(int)
    rows = np.floor(yy).astype(int)
    (dx, dy) = (xx - cols, yy - rows)
    out = np.zeros(xx.shape, dtype=np.float64)
    supported = np.ones(xx.shape, dtype=bool)
    for dr, dc, weight in (
        (0, 0, (1 - dy) * (1 - dx)),
        (0, 1, (1 - dy) * dx),
        (1, 0, dy * (1 - dx)),
        (1, 1, dy * dx),
    ):
        (r, c) = (rows + dr, cols + dc)
        inside = (r >= 0) & (r < values.shape[0]) & (c >= 0) & (c < values.shape[1])
        r = r.clip(0, values.shape[0] - 1)
        c = c.clip(0, values.shape[1] - 1)
        contributor = inside & valid[r, c]
        supported &= (weight <= 1e-10) | contributor
        out += weight * np.where(contributor, values[r, c], 0)
    return (out.astype("float32"), supported)


def reference(row):
    """Return the common centre reference, mask, projected transform and raw distances."""
    import rasterio
    from rasterio.transform import Affine, array_bounds

    from .data import CORE, LAYERS

    common = np.ones((SIZE, SIZE), dtype=bool)
    for key in LAYERS:
        with rasterio.open(row[key]) as ds:
            t = ds.transform
            if (
                ds.crs is None
                or ds.crs.to_epsg() != 32650
                or t.b
                or t.d
                or t.a <= 0
                or t.e >= 0
                or ds.count != (3 if key == "img" else 1)
                or any(v != 1 for v in ds.scales)
                or any(v != 0 for v in ds.offsets)
            ):
                raise ValueError("Use north-up unscaled UTM zone 50N tiles")
            values = ds.read()
            valid = (ds.read_masks() > 0) & np.isfinite(values)
            if key == "img":
                if values.dtype != np.uint8:
                    raise ValueError("Expected byte RGB")
                target = t * Affine.scale(ds.width / SIZE, ds.height / SIZE)
                bounds = np.asarray(ds.bounds)
                center = target * Affine.translation(64, 64)
            elif key == "noise":
                ref, ok = bilinear_reference(values[0], valid[0] & (values[0] > -9999), t, target)
                common &= ok
                continue
            else:
                left, bottom, right, top = array_bounds(128, 128, center)
                if (
                    np.max(np.abs(ds.bounds - bounds)) > max(2.0, *ds.res) + 1e-6
                    or ds.bounds.left > left
                    or ds.bounds.bottom > bottom
                    or ds.bounds.right < right
                    or ds.bounds.top < top
                ):
                    raise ValueError("Auxiliary grid misses the core or exceeds tolerance")
                if key == "road_mask" and not np.isin(values[valid], [0, 1]).all():
                    raise ValueError("Expected binary road mask")
                if key == "road_distance":
                    rr, cc = np.indices((128, 128), dtype=np.float64)
                    x, y = center * (cc + 0.5, rr + 0.5)
                    c, r = ~t * (x, y)
                    r, c = np.floor(r).astype(int), np.floor(c).astype(int)
                    distances = np.where(
                        valid[0, r, c] & (values[0, r, c] >= 0), values[0, r, c], np.nan
                    ).astype(np.float32)
            idx = np.arange(SIZE) + 0.5
            ri, ci = (idx * ds.height / SIZE).astype(int), (idx * ds.width / SIZE).astype(int)
            common &= valid[:, ri[:, None], ci].all(axis=0)
    mask = common[CORE]
    if not mask.any():
        raise ValueError("Empty evaluation core")
    return np.where(mask, ref[CORE], np.nan), mask, center, distances

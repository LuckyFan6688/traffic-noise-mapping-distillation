"""Pool valid pixel occurrences by summing sufficient statistics."""

import numpy as np

FIELDS = (
    "valid_pixels",
    "absolute_error_sum",
    "squared_error_sum",
    "error_sum",
    "reference_sum",
    "reference_squared_sum",
    "within_1",
    "within_2",
    "within_3",
    "within_5",
)


def totals(y, pred, mask):
    truth = y[mask].astype(np.float64)
    error = pred[mask].astype(np.float64) - truth
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite error on valid pixels")
    ae = np.abs(error)
    return np.array(
        [
            truth.size,
            ae.sum(),
            np.square(error).sum(),
            error.sum(),
            truth.sum(),
            np.square(truth).sum(),
            *[(ae <= t).sum() for t in (1, 2, 3, 5)],
        ],
        dtype=np.float64,
    )


def metrics(s):
    n, sa, se, bias, sy, syy, *hits = s
    if not n:
        return {"valid_pixels": 0}
    sst = syy - sy * sy / n
    return dict(
        valid_pixels=int(n),
        MAE=float(sa / n),
        RMSE=float(np.sqrt(se / n)),
        R2=float(1 - se / sst) if sst > 0 else None,
        MBE=float(bias / n),
        **{f"within_{t}_fraction": float(v / n) for t, v in zip((1, 2, 3, 5), hits)},
    )

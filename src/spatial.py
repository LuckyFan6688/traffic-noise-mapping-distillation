"""Paired, spatially clustered inference for the frozen Beijing cohort."""

import numpy as np
import pandas as pd

CONTRASTS = (
    ("R50-DLv3+", "R50-U++", "ResNet50 decoder comparison"),
    ("R50-U++", "R50-FPN", "ResNet50 FPN comparison"),
    ("R50-U++", "EBU-7", "U-Net++ encoder comparison"),
    ("EBU-7", "MBU-7", "U-Net++ with scale-adapted MiT"),
    ("EBU-7", "EBUC-7", "Attention with all priors"),
    ("EBU-3", "EBUC-3", "Attention with RGB"),
    ("EBU-3", "EBU-6", "Road features"),
    ("EBU-3", "EBU-4", "Building height"),
    ("EBU-3", "EBU-7", "All spatial priors"),
    ("EBU-6", "EBU-7", "Adding building height to road inputs"),
    ("EBU-4", "EBU-7", "Adding roads to building-height inputs"),
    ("EBUC-7", "EBUC-3", "Removing auxiliary input with attention"),
    ("EBUC-3-SL", "EBUC-3-OKD", "Output distillation"),
    ("EBUC-3-SL", "EBUC-3-FKD", "Feature distillation"),
    ("EBUC-3-SL", "EBUC-3-OFKD", "Joint distillation"),
    ("EBUC-7-OPT", "EBUC-3-OKD", "Teacher versus output student"),
    ("EBUC-7-OPT", "EBUC-3-FKD", "Teacher versus feature student"),
    ("EBUC-7-OPT", "EBUC-3-OFKD", "Teacher versus joint student"),
)
BLOCKS = ((2000, 0), (1000, 0), (3000, 0), (2000, 1000))
SEED = 42
N_BOOTSTRAP = 4000
MIN_BLOCKS = 8


def resample_blocks(pair, size, shift):
    """Return clustered sample-weighted and pooled-pixel differences."""
    coords = pair[["center_x", "center_y"]].to_numpy(float)
    if not np.isfinite(coords).all():
        raise ValueError("Non-finite frozen projected coordinates")
    cell = np.floor((coords - shift) / size).astype(int)
    data = pd.DataFrame(
        {
            "east": cell[:, 0],
            "north": cell[:, 1],
            "tiles": 1,
            "d_mae": pair["delta_MAE"],
            "d_rmse": pair["delta_RMSE"],
            "pixels": pair["valid_pixels_a"],
            "d_sae": pair["absolute_error_sum_b"] - pair["absolute_error_sum_a"],
            "sse_a": pair["squared_error_sum_a"],
            "sse_b": pair["squared_error_sum_b"],
        }
    )
    aggregate = data.groupby(["east", "north"], sort=True).sum()
    k = len(aggregate)
    row = {
        "block_size_m": size,
        "origin_shift_m": shift,
        "occupied_blocks": k,
        "largest_block_samples": int(aggregate.tiles.max()),
        "valid_resamples": 0,
        "few_blocks_warning": k < 20,
    }
    if k < MIN_BLOCKS:
        return row

    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(k, np.full(k, 1 / k), size=N_BOOTSTRAP)
    resampled = (counts @ aggregate.to_numpy()).T
    tiles, d_mae, d_rmse, pixels, d_sae, sse_a, sse_b = resampled
    estimates = {
        "sample_MAE": (d_mae / tiles, pair.delta_MAE.mean()),
        "sample_RMSE": (d_rmse / tiles, pair.delta_RMSE.mean()),
        "pooled_MAE": (d_sae / pixels, aggregate.d_sae.sum() / aggregate.pixels.sum()),
        "pooled_RMSE": (
            np.sqrt(sse_b / pixels) - np.sqrt(sse_a / pixels),
            np.sqrt(aggregate.sse_b.sum() / aggregate.pixels.sum())
            - np.sqrt(aggregate.sse_a.sum() / aggregate.pixels.sum()),
        ),
    }
    row["valid_resamples"] = N_BOOTSTRAP
    for key, (draws, observed) in estimates.items():
        low, high = np.quantile(draws, [0.025, 0.975])
        row.update({f"{key}_delta": observed, f"{key}_ci_low": low, f"{key}_ci_high": high})
        if key == "sample_MAE":
            row["p_bootstrap_centered_two_sided"] = (
                1 + np.count_nonzero(np.abs(draws - observed) >= abs(observed))
            ) / (N_BOOTSTRAP + 1)
    return row


def holm_adjust(p_values):
    """Holm adjustment across the predeclared family, including absent tests."""
    raw = np.asarray(p_values, float)
    order = np.argsort(np.where(np.isfinite(raw), raw, 1.0))
    finite_raw = np.nan_to_num(raw, nan=1.0)
    adjusted = np.empty_like(raw)
    adjusted[order] = np.maximum.accumulate(
        np.minimum(1.0, finite_raw[order] * np.arange(len(raw), 0, -1))
    )
    adjusted[~np.isfinite(raw)] = np.nan
    return adjusted


def paired_analysis(model_samples, common):
    summary, bootstrap, tiles = [], [], []
    axes = common[["sample_id", "center_x", "center_y"]]
    for a, b, hypothesis in CONTRASTS:
        identity = {
            "baseline": a,
            "comparison": b,
            "contrast": f"{b} - {a}",
            "question": hypothesis,
        }
        if a not in model_samples or b not in model_samples:
            summary.append({**identity, "paired_samples": 0, "status": "Missing accepted model"})
            continue
        columns = [
            "sample_id",
            "MAE",
            "RMSE",
            "valid_pixels",
            "absolute_error_sum",
            "squared_error_sum",
        ]
        pair = (
            model_samples[a][columns]
            .merge(
                model_samples[b][columns],
                on="sample_id",
                validate="one_to_one",
                suffixes=("_a", "_b"),
            )
            .merge(axes, on="sample_id", validate="one_to_one")
            .sort_values("sample_id")
            .reset_index(drop=True)
        )
        if len(pair) != len(axes) or (pair.valid_pixels_a != pair.valid_pixels_b).any():
            raise ValueError(f"Unequal common samples or valid-pixel counts for {a} and {b}")
        pair["delta_MAE"] = pair.MAE_b - pair.MAE_a
        pair["delta_RMSE"] = pair.RMSE_b - pair.RMSE_a
        pair["MAE_improvement_pct"] = -100 * pair.delta_MAE / pair.MAE_a.replace(0, np.nan)
        cutoff = pair.MAE_a.quantile(0.90)
        pair["baseline_top_decile_MAE"] = pair.MAE_a >= cutoff
        pair["baseline"], pair["comparison"] = a, b
        tiles.append(pair)
        diff = pair.delta_MAE
        sd = diff.std(ddof=1)
        hard = pair[pair.baseline_top_decile_MAE]
        summary.append(
            {
                **identity,
                "paired_samples": len(pair),
                "status": "Accepted",
                "sample_MAE_delta": diff.mean(),
                "sample_RMSE_delta": pair.delta_RMSE.mean(),
                "median_MAE_delta": diff.median(),
                "P10_MAE_delta": diff.quantile(0.10),
                "P90_MAE_delta": diff.quantile(0.90),
                "paired_standardized_MAE_effect_dz": diff.mean() / sd if sd > 0 else np.nan,
                "sample_win_pct": 100 * (diff < 0).mean(),
                "sample_tie_pct": 100 * (diff == 0).mean(),
                "median_sample_improvement_pct": pair.MAE_improvement_pct.median(),
                "difficult_sample_baseline_MAE_cutoff_dB": cutoff,
                "difficult_sample_count": len(hard),
                "difficult_sample_mean_delta_MAE": hard.delta_MAE.mean(),
                "difficult_sample_win_pct": 100 * (hard.delta_MAE < 0).mean(),
            }
        )
        bootstrap.extend(
            {**identity, **resample_blocks(pair, size, shift)} for size, shift in BLOCKS
        )

    robust = pd.DataFrame(bootstrap)
    headline = pd.DataFrame(summary)
    if not robust.empty:
        primary = robust[(robust.block_size_m == 2000) & (robust.origin_shift_m == 0)].copy()
        if "p_bootstrap_centered_two_sided" in primary:
            kd = primary.set_index(["baseline", "comparison"])["p_bootstrap_centered_two_sided"]
            family = [("EBUC-3-SL", m) for m in ("EBUC-3-OKD", "EBUC-3-FKD", "EBUC-3-OFKD")]
            adjusted = dict(zip(family, holm_adjust([kd.get(item, np.nan) for item in family])))
            primary["p_holm_three_KD"] = [
                adjusted.get((r.baseline, r.comparison), np.nan) for r in primary.itertuples()
            ]
        candidates = ["contrast", "occupied_blocks", "valid_resamples", "few_blocks_warning"]
        candidates += [
            column
            for column in primary
            if column.endswith(("_ci_low", "_ci_high")) or column.startswith("p_")
        ]
        headline = headline.merge(
            primary[candidates], on="contrast", how="left", validate="one_to_one"
        )
    tile_table = pd.concat(tiles, ignore_index=True) if tiles else pd.DataFrame()
    return headline, robust, tile_table


def distance_intervals(source, external, repetitions=N_BOOTSTRAP):
    """Stratify block resampling by city and share weights across models."""
    fields = ["valid_pixels", "error_sum", "n0", "sa0", "n2", "sa2"]

    def estimate(s):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.stack(
                [s[..., 1] / s[..., 0], s[..., 5] / s[..., 4] - s[..., 3] / s[..., 2]], axis=-1
            )

    output = []
    for size in (1000, 2000, 3000):
        rng = np.random.default_rng(SEED)
        for scope, data in (("validation", source), ("external", external)):
            frame = data.copy()
            frame["x"] = np.floor(frame.center_x / size).astype(int)
            frame["y"] = np.floor(frame.center_y / size).astype(int)
            models = sorted(frame.model.unique())
            sums = np.zeros((len(models), repetitions, len(fields)))
            for _, city in frame.groupby("city"):
                blocks = city.groupby(["x", "y", "model"])[fields].sum()
                places = sorted({(x, y) for x, y, _ in blocks.index})
                n = len(places)
                weights = rng.multinomial(n, np.full(n, 1 / n), size=repetitions)
                for i, model in enumerate(models):
                    matrix = np.asarray(
                        [blocks.loc[(x, y, model)].to_numpy(float) for x, y in places]
                    )
                    sums[i] += weights @ matrix
            for i, model in enumerate(models):
                point = estimate(frame.loc[frame.model == model, fields].sum().to_numpy(float))
                draws = estimate(sums[i])
                for j, name in enumerate(("Overall_MBE", "Distal_minus_Proximal_MAE")):
                    good = draws[np.isfinite(draws[:, j]), j]
                    lo, hi = np.quantile(good, [0.025, 0.975]) if len(good) else (np.nan, np.nan)
                    output.append(
                        {
                            "model": model,
                            "scope": scope,
                            "size": size,
                            "metric": name,
                            "estimate": point[j],
                            "low": lo,
                            "high": hi,
                            "valid": len(good),
                        }
                    )
    return pd.DataFrame(output)


def read_common(files, cities):
    frames = []
    keys = None
    for path in files:
        data = pd.read_csv(path, dtype={"sample_id": str})
        if set(data.city) != cities or data.model.nunique() != 1:
            raise ValueError("Each input must describe one model and the expected cities")
        identity = data.set_index(["city", "sample_id"], verify_integrity=True).sort_index()[
            ["valid_pixels", "reference_sum", "reference_squared_sum", "center_x", "center_y"]
        ]
        if keys is not None and not keys.equals(identity):
            raise ValueError("Cohorts or references differ")
        keys = identity
        frames.append(data)
    result = pd.concat(frames, ignore_index=True)
    if result.model.nunique() != len(files):
        raise ValueError("Duplicate model")
    return result


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", nargs="+", required=True)
    parser.add_argument("--source", nargs="+")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=False)
    external = read_common(args.external, {"Beijing"})
    grouped = dict(tuple(external.groupby("model")))
    if len(grouped) > 1:
        summary, intervals, pairs = paired_analysis(grouped, next(iter(grouped.values())))
        for name, frame in (("summary", summary), ("intervals", intervals), ("pairs", pairs)):
            frame.to_csv(folder / (name + ".csv"), index=False)
    if args.source:
        source = read_common(args.source, {"Tianjin", "Shijiazhuang"})
        if set(source.model) != set(external.model):
            raise ValueError("Use the same models for both scenarios")
        distance_intervals(source, external).to_csv(folder / "distance_intervals.csv", index=False)


if __name__ == "__main__":
    main()

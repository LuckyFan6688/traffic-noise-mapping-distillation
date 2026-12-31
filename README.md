# Traffic noise mapping with asymmetric knowledge distillation

Estimate a morning-peak simulation field from urban imagery and spatial predictors. A seven-channel teacher transfers information to RGB-only students. The [protocol](docs/protocol.md) describes the 18 configurations, city holdout, historical data reuse and two evaluation paths. See [data sources](docs/data_sources.md) for acquisition details and unresolved metadata.

## Model selection

| Purpose | Paper names |
| --- | --- |
| Encoder and decoder comparisons | R50-DLv3+, R50-PSP, R50-FPN, R50-U++, MBU-7, EBF-7 |
| Spatial predictors | EBU-3, EBU-4, EBU-6, EBU-7 |
| Attention | EBUC-3, EBUC-7 |
| Optimized teacher and supervised comparison | EBUC-7-OPT, EBU-7-OPT |
| RGB supervision and distillation | EBUC-3-SL, EBUC-3-OKD, EBUC-3-FKD, EBUC-3-OFKD |

## Quick check

Run from the repository root in a Python 3.10 environment. Install the dependencies once. For GPU use, select a compatible PyTorch build before installing the other requirements.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.benchmark EBUC-3-FKD --device cpu --batch 1
```

The tests generate temporary synthetic arrays, rasters and random weights. They exercise preparation, masking, regression, feature and output distillation, RGB-only inference, both evaluation paths and unequal-count pooling. The benchmark command uses random inputs. Neither command downloads weights or starts training. No research data, manifests, fitted statistics, checkpoints, predictions or paper result tables are included. These checks cannot reproduce the reported numerical results.

## Private inputs

Use the exact model names from Tables A1 and A2, including capitalization and plus signs. The [experiment catalog](configs/experiments.json) uses these names for command arguments, training statistics and comparison outputs. For example, R50-U++ selects the ResNet50 model with a U-Net++ decoder. The [path example](configs/paths.example.json) resolves paths relative to the configuration file. Keep local data and outputs outside version control. All output directories for preparation, training, scoring and inference must be new.

1. Supply registered, north-up EPSG:32650 GeoTIFF mosaics. Use three byte bands for `img` and one band per other layer. Keep the original grids. Use -9999 for invalid simulation cells. Supply headered UTF-8 CSVs for eligible centers (`city,x,y` in projected metres) and selected validation blocks (`city,east,north` with integer grid indices). City tokens are `Tianjin`, `Shijiazhuang` and `Beijing`. Block membership requires the private historical selection.
2. Run preparation, or start from already prepared tiles with the schema below. Preparation writes per-layer tiles, `tiles.csv` and `overlap.json` under the chosen output folder. Check the source partition and overlap counts against the protocol before fitting.
3. Fit a supervised model and retain its `best.pth`, `stats.json` and `history.json`. Only the explicit training option allows pretrained encoder retrieval. Use a BF16-capable CUDA device for optimized runs. Training expects the original sample counts. Use one separate environment per historical training stack.
4. For EBUC-3-OKD, EBUC-3-FKD and EBUC-3-OFKD, supply the same frozen EBUC-7-OPT checkpoint and its training statistics. Use separate output folders for each run. Train EBUC-3-SL independently as the RGB supervised control.
5. Use the checkpoint matching each statistics file. Source archive scoring, uniform source scoring and external scoring are distinct commands. Each writes `metrics.json` and `samples.csv`. Only the prediction command writes maps.
6. Compare paired samples and measure efficiency. Repeat strict evaluation for each model listed in a comparison before calling the spatial command.

### Preparation and training with private materials

```sh
python -m src.prepare --config configs/paths.example.json --out private/prepared
python -m src.train EBUC-7-OPT --manifest private/prepared/tiles.csv --out runs/EBUC-7-OPT --allow-imagenet
python -m src.train EBUC-3-SL --manifest private/prepared/tiles.csv --out runs/EBUC-3-SL --allow-imagenet
python -m src.train EBUC-3-FKD --manifest private/prepared/tiles.csv --teacher runs/EBUC-7-OPT/best.pth --teacher-stats runs/EBUC-7-OPT/stats.json --out runs/EBUC-3-FKD --allow-imagenet
```

### Manifest contract

Use the following header for prepared tiles. Path fields are relative to the CSV directory. Supply one unique key per city and tile. Use `train` for augmented source data, `validation` for unaugmented source validation, and `external` for Beijing. Set `disjoint` to 1 only for audited source validation tiles with strictly positive separation from all training footprints. Leave it blank if unknown. Training never reads validation or external rows to fit statistics.

```text
city,key,split,disjoint,img,building_height,road_distance,road_mask,road_width,noise
```

For standalone RGB predictions, a private CSV with just `city,key,split,img` and split `predict` is sufficient. Use a bare PyTorch state dictionary. Statistics JSON contains `experiment`, `label_min` and `label_max`. For EBUC-7-OPT and EBU-7-OPT include `aux` with `mean` and `std` entries per continuous auxiliary channel. Use only trusted local weights and corresponding training statistics.

### Evaluation, inference and timing

```sh
python -m src.evaluate archive EBUC-3-FKD --split validation --manifest private/prepared/tiles.csv --weights runs/EBUC-3-FKD/best.pth --stats runs/EBUC-3-FKD/stats.json --out runs/legacy
python -m src.evaluate strict EBUC-3-FKD --split validation --manifest private/prepared/tiles.csv --weights runs/EBUC-3-FKD/best.pth --stats runs/EBUC-3-FKD/stats.json --out runs/source
python -m src.evaluate strict EBUC-3-FKD --split external --manifest private/prepared/tiles.csv --weights runs/EBUC-3-FKD/best.pth --stats runs/EBUC-3-FKD/stats.json --out runs/external
python -m src.evaluate strict EBUC-3-SL --split external --manifest private/prepared/tiles.csv --weights runs/EBUC-3-SL/best.pth --stats runs/EBUC-3-SL/stats.json --out runs/control
python -m src.evaluate predict EBUC-3-FKD --split predict --manifest private/rgb.csv --weights runs/EBUC-3-FKD/best.pth --stats runs/EBUC-3-FKD/stats.json --out runs/maps
python -m src.spatial --external runs/control/samples.csv runs/external/samples.csv --out runs/paired
python -m src.spatial --external runs/external/samples.csv --source runs/source/samples.csv --out runs/distance
python -m src.benchmark EBUC-3-FKD --device cuda --batch 8 --manifest private/prepared/tiles.csv --weights runs/EBUC-3-FKD/best.pth --stats runs/EBUC-3-FKD/stats.json
```

The scoring commands default to CPU and batch one. Use `--device cuda --batch 8` for the common GPU evaluation after checking batch equivalence. Archive evaluation stays at batch one. For the full three-contrast Holm family, pass external sample files for EBUC-3-SL, EBUC-3-OKD, EBUC-3-FKD and EBUC-3-OFKD together. The paired example contains only one of those contrasts.

## Terms

A software license is pending author selection. See [attribution and rights](NOTICE.md).

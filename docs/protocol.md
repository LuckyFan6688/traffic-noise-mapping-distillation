# Experimental protocol

The [catalog](../configs/experiments.json) uses the 18 model names from Tables A1 and A2 as its keys. Each entry specifies channel order, optimizer settings and the recorded training environment. Each model maps its inputs to a one-channel sigmoid field. U++ denotes U-Net++. BH is building height. RA comprises road distance, mask and width, in that order. All seven-channel inputs are RGB, BH, RA.

| Model | Encoder | Decoder | Input | CBAM | Batch | Training |
| --- | --- | --- | --- | --- | ---: | --- |
| R50-DLv3+ | ResNet50 | DeepLabV3+ | 7 | no | 4 | standard |
| R50-PSP | ResNet50 | PSPNet | 7 | no | 4 | standard |
| R50-FPN | ResNet50 | FPN | 7 | no | 4 | standard |
| R50-U++ | ResNet50 | U++ | 7 | no | 4 | standard |
| MBU-7 | MiT-B1 | U++ | 7 | no | 4 | standard |
| EBF-7 | EfficientNet-B4 | FPN | 7 | no | 4 | standard |
| EBU-3 | EfficientNet-B4 | U++ | RGB | no | 4 | standard |
| EBU-4 | EfficientNet-B4 | U++ | RGB + BH | no | 4 | standard |
| EBU-6 | EfficientNet-B4 | U++ | RGB + RA | no | 4 | standard |
| EBU-7 | EfficientNet-B4 | U++ | 7 | no | 4 | standard |
| EBUC-3 | EfficientNet-B4 | U++ | RGB | yes | 4 | standard |
| EBUC-7 | EfficientNet-B4 | U++ | 7 | yes | 4 | standard |
| EBUC-7-OPT | EfficientNet-B4 | U++ | 7 | yes | 64 | optimized teacher |
| EBU-7-OPT | EfficientNet-B4 | U++ | 7 | no | 32 | optimized supervised |
| EBUC-3-SL | EfficientNet-B4 | U++ | RGB | yes | 32 | supervised |
| EBUC-3-OKD | EfficientNet-B4 | U++ | RGB | yes | 32 | output KD |
| EBUC-3-FKD | EfficientNet-B4 | U++ | RGB | yes | 32 | feature KD |
| EBUC-3-OFKD | EfficientNet-B4 | U++ | RGB | yes | 32 | joint KD |

R50-DLv3+ uses output stride 16. R50-PSP uses depth 3 and upsampling 8. MBU-7 adapts the RGB patch projection by cycling channels and scaling weights by 3/7. Nearest upsampling of the quarter-scale feature supplies the missing half-scale skip. MBU-7 was manually stopped after epoch 87 in the study. CBAM applies channel then spatial attention after decoding and before the segmentation head. EBUC-7 uses the standard training profile. EBUC-3 is the standard attention comparison. EBUC-3-SL supplies the supervised control for the student series.

## Cohorts and geometry

A nominal 500 m central unit receives a 1,000 m square context window. Each native grid is cropped with all touched pixels. Pixel rounding and source extents can change tile shapes. North-up projected inputs use EPSG:32650. The restored split uses the original center point to index an unrotated 3 km grid by flooring each coordinate divided by 3,000. The historical layout used dispersed validation blocks with city quotas and distribution and overlap diagnostics. There were nine validation blocks in Tianjin and two in Shijiazhuang. Exact membership requires the private eligible centers and chosen block list. The preparation script applies that selection. It does not rerun exploratory candidate selection.

| City | Original training | Validation | External |
| --- | ---: | ---: | ---: |
| Tianjin | 1,851 | 463 | 0 |
| Shijiazhuang | 104 | 26 | 0 |
| Beijing | 0 | 0 | 492 |

The 2,444 source tiles yield 1,955 training and 489 validation tiles. Only training is expanded to 9,775. Four additional draws per tile use independent horizontal and vertical flips (0.5 each) and rotation (0.3, a random nonzero quarter-turn). The same geometry is applied across all layers. One to three of the five RGB copies are selected for brightness, contrast and saturation changes, each with probability 0.8 and factor uniform on [0.7, 1.3]. The example augmentation seed controls new draws. Historical augmentation draws were not logged. Augmented arrays serve training only.

Before augmentation, audit the union of the five input-layer footprints per tile, excluding labels. Expanded windows create 2,950 positive-area train/validation pairs affecting 345 validation tiles. The retrospective subset excludes touches and overlaps and retains 144 (139 Tianjin, five Shijiazhuang). Those checkpoints were still selected on all 489 tiles. Beijing did not enter fitting, normalization or checkpoint selection for these runs. The same Beijing cases had earlier project roles (344 training, 74 validation, 74 test). Consequently this is a city holdout for the present runs, with prior project exposure. It measures transfer to one city and one scenario.

## Training and inference

Each layer is read separately with nearest array resizing to 256 by 256. RGB is divided by 255. Auxiliary NaNs are replaced by zero. EBUC-7-OPT and EBU-7-OPT standardize height, distance and width using the augmented training population mean and standard deviation plus 1e-6. The binary mask stays unchanged. KD uses EBUC-7-OPT statistics for the teacher branch. The EBUC-7-OPT protocol inherited the 0.001 learning rate, plateau schedule and training label scale from an exploratory reference. These settings are explicit here. The code can refit the scale on supplied source training data. The optimized no-attention comparison differs from EBUC-7-OPT in batch and environment as well as attention.

The scale scan replaces labels at or below -9999 with NaN and uses Pillow bilinear resizing. Training labels use nearest resizing, validity above -9999 and min-max scaling clipped to [0,1]. Loss is summed squared error on valid central 128 by 128 pixels divided by the mask sum plus 1e-6. Training uses seed 42, ImageNet encoders, Adam, learning rate 0.001, zero weight decay and at most 300 epochs. Validation uses FP32, one tile per batch. Select the first strict minimum in the mean per-tile supervised validation loss.

- Standard runs use FP32, constant learning rate and early stopping after 10 unimproved epochs.
- Optimized and student runs use BF16 CUDA autocast with FP32 losses, deterministic cuDNN and disabled TF32. The shuffle seed is 42 plus the zero-based epoch. ReduceLROnPlateau uses factor 0.5, patience 5, relative threshold 0.0001, zero cooldown and floor 0.000001. Early stopping patience is 30.

The objective is supervised MSE plus alpha times masked output MSE plus beta times feature loss. The (alpha, beta) pairs are SL (0, 0), OKD (0.5, 0), FKD (0, 0.1) and OFKD (0.5, 0.1). EBUC-7-OPT is frozen in evaluation mode for KD. The five corresponding encoder outputs exclude the input. Crop each scale to the central half of each axis, L2-normalize channel vectors at each location, area-resize the central validity mask and divide the weighted squared difference by the valid weight sum times channel count plus 1e-6. Average the five losses equally without projection. SL needs no teacher. Deployment of any student needs RGB, its own weights and the training label scale.

## Evaluation paths

- **Archive** reconstructs the source validation path. Denormalize predictions with training limits, resize to native RGB shape using first-order scikit-image interpolation with antialiasing, then bilinearly resize to 256 with Pillow. The historical reference uses the pooled validation label range for its own clip and inverse transform. This step is confined to archive evaluation. Mask invalid labels and crop the center.
- **Strict** uses training limits for predictions and unscaled simulation labels. On the RGB model grid, require valid native contributors for every non-negligible bilinear label weight. Intersect with the nearest-read valid masks of RGB and all four auxiliaries. The common center support is identical across models, including RGB learners. Labels and auxiliary masks are needed for this comparison only. Source and Beijing evaluations are separate.
- **Predict** writes the projected central field in dB(A) with no label or unused channels. The outputs are indexed by manifest order.

Residual equals prediction minus simulation. Sum sufficient statistics in float64 for each city and the pooled sample. MAE is the absolute sum divided by valid count. RMSE is the square root of total squared error divided by total count. R² uses the pooled reference mean and is undefined for constant labels. MBE is the signed mean. Threshold fractions use inclusive absolute errors of 1, 2, 3 and 5 dB. Repeated geographic pixels count as separate occurrences. Keep archived and strict metrics in separate rows even when labels match.

For post hoc road analysis, sample the original distance grid at projected prediction centers. Primary intervals are up to 20 m, above 20 through 50 m and above 50 m. Sensitivity boundaries are 10/50, 30/50, 20/40 and 20/75 m. Distance alone cannot identify block interiors. Spatial intervals use 4,000 occupied-block bootstrap draws, seed 42, 2 km primary and 1 and 3 km sensitivity. Bias and distal-minus-proximal MAE contrasts resample separately within each city with shared model weights. Paired Beijing contrasts include a shifted 2 km grid, report equal-tile and pooled-pixel differences, skip intervals below eight blocks and apply Holm adjustment to the three primary student comparisons.

## Environments and efficiency

| Runs | Python | PyTorch / CUDA / cuDNN code | SMP | NumPy / rasterio | Training GPU |
| --- | --- | --- | --- | --- | --- |
| EBUC-3 and EBU-7-OPT | 3.11.18 | 2.9.1+cu128 / 12.8 / 91002 | 0.6.0 | 2.4.6 / 1.4.4 | RTX 5070 Ti |
| Other 16 | 3.10.14 | 2.1.2 / 11.8 / 8700 | 0.3.3 | 1.26.4 / 1.4.4 | RTX 4080 SUPER |

SMP denotes segmentation-models-pytorch. The supplied requirements describe the separate inference and test environment. Use the historical stacks separately for training. The original builds, pretrained files, data order, caching, manual stop and augmentations affect reproducibility. The scripts consolidate the calculation paths and omit notebook plotting, caching, device probing and automatic resumption. A full training run has not been repeated for this release.

The common benchmark used FP32 on a GTX 1660 Ti. Model latency is the median of eight synchronized batch-one forwards after warm-up. Throughput divides the number of images by summed forward time, using batches of eight after a numerical check. Timer boundaries exclude disk reads and transfers. Peak GPU memory is allocated PyTorch memory during the benchmark. Analytical FLOPs are twice the MAC count for convolution, transposed convolution, linear layers and MiT attention matrix products. They omit activation, interpolation, normalization and elementwise costs. Hardware and software changes can alter timing.

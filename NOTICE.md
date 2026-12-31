# Attribution and rights

The authors have not selected a software license for this code. Public availability alone does not grant a general license to reuse, modify or distribute it. No data or pretrained weights are distributed here.

The models use the segmentation_models.pytorch library by Pavel Iakubovskii and contributors, including its encoder, decoder and initialization interfaces. The attention mechanism follows Woo et al., *CBAM: Convolutional Block Attention Module* (ECCV 2018). Encoder initialization uses ImageNet weights supplied through the corresponding model libraries only on explicit request.

PyTorch, TorchVision, timm, NumPy, SciPy, scikit-image, Pillow, rasterio/GDAL, Shapely and pandas are separate dependencies. Their respective licenses and attribution terms apply. This repository does not vendor these dependencies.

Road centerlines are credited to © OpenStreetMap contributors. Building and selected traffic inputs are attributed to AMap. CadnaA is commercial software from DataKustik. See [data sources](docs/data_sources.md) for the scope of use and outstanding metadata.

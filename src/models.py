"""Architectures extracted from the training notebooks. No weights are fetched by default."""

import inspect

import segmentation_models_pytorch as smp
import torch
from segmentation_models_pytorch.base import SegmentationHead, initialization
from segmentation_models_pytorch.decoders.unetplusplus.decoder import (
    UnetPlusPlusDecoder,
)
from torch import nn


class ResNet50DeepLabV3Plus(nn.Module):
    def __init__(self, encoder_name, encoder_weights, in_channels, classes, activation):
        super().__init__()
        self.model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
            encoder_depth=5,
            encoder_output_stride=16,
            upsampling=4,
        )

    def forward(self, x):
        masks = self.model(x)
        if (
            masks.ndim != 4
            or masks.shape[0] != x.shape[0]
            or masks.shape[1] != 1
            or (masks.shape[-2:] != x.shape[-2:])
        ):
            raise RuntimeError(
                f"R50-DLv3+ DeepLabV3+ output must be [B,1,H,W] matching input spatial size: input={tuple(x.shape)}, output={tuple(masks.shape)}"
            )
        return masks


class ResNet50PSPNet(nn.Module):
    def __init__(self, encoder_name, encoder_weights, in_channels, classes, activation):
        super().__init__()
        self.model = smp.PSPNet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
            encoder_depth=3,
            upsampling=8,
        )

    def forward(self, x):
        masks = self.model(x)
        if (
            masks.ndim != 4
            or masks.shape[0] != x.shape[0]
            or masks.shape[1] != 1
            or (masks.shape[-2:] != x.shape[-2:])
        ):
            raise RuntimeError(
                f"R50-PSP PSPNet output must be [B,1,H,W] matching input spatial size: input={tuple(x.shape)}, output={tuple(masks.shape)}"
            )
        return masks


class ResNet50FPN(nn.Module):
    def __init__(self, encoder_name, encoder_weights, in_channels, classes, activation):
        super().__init__()
        self.model = smp.FPN(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
            upsampling=4,
        )

    def forward(self, x):
        masks = self.model(x)
        if (
            masks.ndim != 4
            or masks.shape[0] != x.shape[0]
            or masks.shape[1] != 1
            or (masks.shape[-2:] != x.shape[-2:])
        ):
            raise RuntimeError(
                f"R50-FPN FPN output must be [B,1,H,W] matching input spatial size: input={tuple(x.shape)}, output={tuple(masks.shape)}"
            )
        return masks


class ResNet50UnetPlusPlus(nn.Module):
    def __init__(self, encoder_name, encoder_weights, in_channels, classes, activation):
        super().__init__()
        self.model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
        )
        self.decoder_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL
            for p in inspect.signature(self.model.decoder.forward).parameters.values()
        )

    def forward(self, x):
        features = self.model.encoder(x)
        decoder_outputs = (
            self.model.decoder(*features) if self.decoder_varargs else self.model.decoder(features)
        )
        out = decoder_outputs[-1] if isinstance(decoder_outputs, (list, tuple)) else decoder_outputs
        if out.dim() == 3:
            out = out.unsqueeze(0)
        elif out.dim() != 4:
            raise RuntimeError(f"Decoder expects [B,C,H,W], got {out.shape}")
        masks = self.model.segmentation_head(out)
        return masks


class MiTB1UnetPlusPlus(nn.Module):
    def __init__(self, encoder_name, encoder_weights, in_channels, classes, activation):
        super().__init__()
        if encoder_name != "mit_b1" or in_channels != 7:
            raise ValueError("MBU-7 requires mit_b1 and 7 input channels")
        self.model = nn.Module()
        encoder = smp.encoders.get_encoder(
            encoder_name, in_channels=3, depth=5, weights=encoder_weights
        )
        old = encoder.patch_embed1.proj
        if old.in_channels != 3 or old.groups != 1:
            raise RuntimeError("Unexpected MiT first patch embedding")
        proj = nn.Conv2d(
            in_channels,
            old.out_channels,
            old.kernel_size,
            stride=old.stride,
            padding=old.padding,
            dilation=old.dilation,
            groups=old.groups,
            bias=old.bias is not None,
            padding_mode=old.padding_mode,
        )
        if encoder_weights is not None:
            with torch.no_grad():
                idx = torch.arange(in_channels) % 3
                proj.weight.copy_(old.weight[:, idx] * (3.0 / in_channels))
                if old.bias is not None:
                    proj.bias.copy_(old.bias)
        encoder.patch_embed1.proj = proj
        self.model.encoder = encoder
        native = tuple(encoder.out_channels)
        if native != (3, 0, 64, 128, 320, 512):
            raise RuntimeError(f"Unexpected MiT-B1 feature metadata: {native}; check SMP version")
        self.model.decoder = UnetPlusPlusDecoder(
            encoder_channels=(in_channels, 64, 64, 128, 320, 512),
            decoder_channels=(256, 128, 64, 32, 16),
            n_blocks=5,
            use_batchnorm=True,
            center=False,
            attention_type=None,
        )
        self.model.segmentation_head = SegmentationHead(
            in_channels=16, out_channels=classes, activation=activation, kernel_size=3
        )
        initialization.initialize_decoder(self.model.decoder)
        initialization.initialize_head(self.model.segmentation_head)
        self.decoder_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL
            for p in inspect.signature(self.model.decoder.forward).parameters.values()
        )

    def forward(self, x):
        features = self.model.encoder.forward_features(x)
        if len(features) != 4:
            raise RuntimeError("MiT-B1 must return four feature stages")
        half = nn.functional.interpolate(
            features[0], size=(x.shape[-2] // 2, x.shape[-1] // 2), mode="nearest"
        )
        features = [x, half, *features]
        decoder_outputs = (
            self.model.decoder(*features) if self.decoder_varargs else self.model.decoder(features)
        )
        out = decoder_outputs[-1] if isinstance(decoder_outputs, (list, tuple)) else decoder_outputs
        masks = self.model.segmentation_head(out)
        if masks.shape != (x.shape[0], 1, x.shape[-2], x.shape[-1]):
            raise RuntimeError(f"MBU-7 output shape mismatch: {masks.shape}")
        return masks


class EfficientNetB4FPN(nn.Module):
    def __init__(self, encoder_name, encoder_weights, in_channels, classes, activation):
        super().__init__()
        self.model = smp.FPN(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
            upsampling=4,
        )

    def forward(self, x):
        masks = self.model(x)
        if (
            masks.ndim != 4
            or masks.shape[0] != x.shape[0]
            or masks.shape[1] != 1
            or (masks.shape[-2:] != x.shape[-2:])
        ):
            raise RuntimeError(
                f"EBF-7 FPN output must be [B,1,H,W] matching input spatial size: input={tuple(x.shape)}, output={tuple(masks.shape)}"
            )
        return masks


class EfficientNetB4UnetPlusPlus(nn.Module):
    def __init__(self, encoder_name, encoder_weights, in_channels, classes, activation):
        super().__init__()
        self.model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
        )
        self.decoder_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL
            for p in inspect.signature(self.model.decoder.forward).parameters.values()
        )

    def forward(self, x):
        features = self.model.encoder(x)
        decoder_outputs = (
            self.model.decoder(*features) if self.decoder_varargs else self.model.decoder(features)
        )
        out = decoder_outputs[-1] if isinstance(decoder_outputs, (list, tuple)) else decoder_outputs
        if out.dim() == 3:
            out = out.unsqueeze(0)
        elif out.dim() != 4:
            raise RuntimeError(f"Decoder expects [B,C,H,W], got {out.shape}")
        masks = self.model.segmentation_head(out)
        return masks


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // reduction, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // reduction, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        (max_out, _) = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class CBAM(nn.Module):
    def __init__(self, in_planes, reduction=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, reduction)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


class AttentionUnetPlusPlus(nn.Module):
    def __init__(self, encoder_name, encoder_weights, in_channels, classes, activation):
        super().__init__()
        self.model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
        )
        decoder_channels = next(
            m for m in self.model.segmentation_head.modules() if isinstance(m, nn.Conv2d)
        ).in_channels
        self.decoder_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL
            for p in inspect.signature(self.model.decoder.forward).parameters.values()
        )
        self.cbam = CBAM(decoder_channels)

    def forward(self, x):
        features = self.model.encoder(x)
        decoder_outputs = (
            self.model.decoder(*features) if self.decoder_varargs else self.model.decoder(features)
        )
        out = decoder_outputs[-1] if isinstance(decoder_outputs, (list, tuple)) else decoder_outputs
        if out.dim() == 3:
            out = out.unsqueeze(0)
        elif out.dim() != 4:
            raise RuntimeError(f"CBAM expects [B,C,H,W], got {out.shape}")
        out = self.cbam(out)
        masks = self.model.segmentation_head(out)
        return masks


class OptimizedUnetPlusPlus(nn.Module):
    def __init__(self, encoder_name, encoder_weights, in_channels, classes, activation):
        super().__init__()
        self.model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
        )
        self.decoder_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL
            for p in inspect.signature(self.model.decoder.forward).parameters.values()
        )

    def forward(self, x):
        features = self.model.encoder(x)
        decoder_outputs = (
            self.model.decoder(*features) if self.decoder_varargs else self.model.decoder(features)
        )
        out = decoder_outputs[-1] if isinstance(decoder_outputs, (list, tuple)) else decoder_outputs
        if out.dim() == 3:
            out = out.unsqueeze(0)
        elif out.dim() != 4:
            raise RuntimeError(f"Decoder expects [B,C,H,W], got {out.shape}")
        masks = self.model.segmentation_head(out)
        return masks


ARCHITECTURES = {
    "ResNet50DeepLabV3Plus": ResNet50DeepLabV3Plus,
    "ResNet50PSPNet": ResNet50PSPNet,
    "ResNet50FPN": ResNet50FPN,
    "ResNet50UnetPlusPlus": ResNet50UnetPlusPlus,
    "MiTB1UnetPlusPlus": MiTB1UnetPlusPlus,
    "EfficientNetB4FPN": EfficientNetB4FPN,
    "EfficientNetB4UnetPlusPlus": EfficientNetB4UnetPlusPlus,
    "AttentionUnetPlusPlus": AttentionUnetPlusPlus,
    "OptimizedUnetPlusPlus": OptimizedUnetPlusPlus,
}


def build(config, *, imagenet=False):
    return ARCHITECTURES[config["architecture"]](
        encoder_name=config["encoder"],
        encoder_weights="imagenet" if imagenet else None,
        in_channels=len(config["channels"]),
        classes=1,
        activation="sigmoid",
    )


def frozen(config, path, device="cpu"):
    model = build(config)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False).to(device)

"""Masked regression and five-scale encoder distillation."""

import torch
import torch.nn.functional as F


def center_crop(tensor, crop_size):
    if tensor.dim() == 4:
        (_, _, H, W) = tensor.shape
        start = ((H - crop_size) // 2, (W - crop_size) // 2)
        return tensor[:, :, start[0] : start[0] + crop_size, start[1] : start[1] + crop_size]
    elif tensor.dim() == 3:
        (_, H, W) = tensor.shape
        start = ((H - crop_size) // 2, (W - crop_size) // 2)
        return tensor[:, start[0] : start[0] + crop_size, start[1] : start[1] + crop_size]
    elif tensor.dim() == 2:
        (H, W) = tensor.shape
        start = ((H - crop_size) // 2, (W - crop_size) // 2)
        return tensor[start[0] : start[0] + crop_size, start[1] : start[1] + crop_size]
    else:
        raise ValueError("Unsupported tensor shape")


def masked_mse_loss(output, target, mask):
    loss = (output - target) ** 2 * mask
    return loss.sum() / (mask.sum() + 1e-06)


def forward_features(model, x, want_features):
    if not want_features:
        return (model(x), None)
    capture = []
    hook = model.model.encoder.register_forward_hook(
        lambda module, args, output: capture.append(output)
    )
    try:
        pred = model(x)
    finally:
        hook.remove()
    if len(capture) != 1 or len(capture[0]) != 6:
        raise RuntimeError("Unexpected encoder feature layout")
    return (pred, tuple(capture[0][1:]))


def normalized_feature_loss(student_features, teacher_features, center_mask):
    terms = []
    for sf, tf in zip(student_features, teacher_features):
        if sf.shape != tf.shape or sf.ndim != 4 or sf.shape[-1] != sf.shape[-2]:
            raise RuntimeError(f"Encoder feature mismatch: {sf.shape} vs {tf.shape}")
        h = sf.shape[-1] // 2
        if h < 1:
            raise RuntimeError("Invalid feature crop")
        a = F.normalize(center_crop(sf, h).float(), p=2, dim=1, eps=1e-06)
        b = F.normalize(center_crop(tf, h).detach().float(), p=2, dim=1, eps=1e-06)
        w = F.interpolate(center_mask.float(), size=a.shape[-2:], mode="area")
        terms.append(((a - b).square() * w).sum() / (w.sum() * a.shape[1] + 1e-06))
    if len(terms) != 5:
        raise RuntimeError("Expected five feature scales")
    return torch.stack(terms).mean()


def objective(model, x, y, mask, config, teacher=None, *, amp=False):
    """Teacher sees seven channels. Student sees its configured channels only."""
    alpha, beta = config["alpha"], config["beta"]
    if alpha or beta:
        if (
            x.shape[1] != 7
            or teacher is None
            or teacher.training
            or any(p.requires_grad for p in teacher.parameters())
        ):
            raise ValueError(
                "Distillation requires all inputs and a frozen EBUC-7-OPT in evaluation mode"
            )
        with torch.no_grad(), torch.autocast(x.device.type, enabled=amp, dtype=torch.bfloat16):
            target, teacher_features = forward_features(teacher, x, bool(beta))
    with torch.autocast(x.device.type, enabled=amp, dtype=torch.bfloat16):
        image = x[:, : len(config["channels"])].contiguous()
        pred, features = forward_features(model, image, bool(beta))
    n = config["center_size"]
    core = center_crop(pred, n).float()
    valid = center_crop(mask, n)
    supervised = masked_mse_loss(core, center_crop(y, n), valid)
    output = (
        masked_mse_loss(core, center_crop(target, n).float(), valid)
        if alpha
        else supervised.new_zeros(())
    )
    feature = (
        normalized_feature_loss(features, teacher_features, valid)
        if beta
        else supervised.new_zeros(())
    )
    return supervised + alpha * output + beta * feature, supervised, output, feature

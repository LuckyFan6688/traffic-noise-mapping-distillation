"""Forward-pass timing and analytical MAC counts."""

import argparse
import json
import statistics
import time
from collections import Counter
from math import prod

import torch
from torch import nn

from . import CATALOG
from .models import build, frozen


def operations(model, x):
    counts = Counter()
    hooks = []

    def count(module, inputs, output):
        if isinstance(module, nn.Conv2d):
            counts["conv"] += (
                output.numel() * (module.in_channels // module.groups) * prod(module.kernel_size)
            )
        elif isinstance(module, nn.ConvTranspose2d):
            counts["transpose"] += (
                inputs[0].numel()
                * (module.out_channels // module.groups)
                * prod(module.kernel_size)
            )
        elif isinstance(module, nn.Linear):
            counts["linear"] += output.numel() * module.in_features

    def attention(width):
        def count_attention(module, inputs, output):
            if inputs[0].ndim != 4:
                raise ValueError("Expected attention probabilities with four dimensions")
            counts["attention"] += 2 * inputs[0].numel() * width

        return count_attention

    try:
        for module in model.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                hooks.append(module.register_forward_hook(count))
            if type(module).__name__ == "Attention" and hasattr(module, "attn_drop"):
                hooks.append(
                    module.attn_drop.register_forward_hook(
                        attention(module.dim // module.num_heads)
                    )
                )
        with torch.inference_mode():
            model(x[:1])
    finally:
        for hook in hooks:
            hook.remove()
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "MACs": dict(counts),
        "GFLOPs": sum(counts.values()) * 2 / 1e9,
    }


@torch.inference_mode()
def benchmark(model, batches, device):
    """Supply preloaded tensors or an iterable. Time only the network."""

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def measure(batch):
        sync()
        start = time.perf_counter()
        pred = model(batch)
        sync()
        return time.perf_counter() - start, pred

    iterator = iter(batches)
    first = next(iterator)
    stats = operations(model, first[:1].to(device))
    single = first[:1].to(device)
    baseline = model(single)
    times = [measure(single)[0] for _ in range(8)]
    if not torch.allclose(baseline, model(first.to(device))[:1], rtol=1e-5, atol=1e-4):
        raise ValueError("Batch equivalence failed")
    del baseline, single
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    total, count = 0.0, 0
    from itertools import chain

    for x in chain([first], iterator):
        seconds, pred = measure(x.to(device))
        if not torch.isfinite(pred).all():
            raise ArithmeticError("Nonfinite prediction")
        total += seconds
        count += x.shape[0]
        del pred
    return dict(
        **stats,
        batch1_ms=statistics.median(times) * 1000,
        batch_size=len(first),
        samples=count,
        images_per_second=count / total,
        peak_MiB=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=CATALOG)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--weights")
    parser.add_argument("--manifest")
    parser.add_argument("--stats")
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    device = torch.device(args.device)
    cfg = CATALOG[args.experiment]
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if args.manifest:
        from . import load_json
        from .data import read_input, read_manifest

        if not args.weights or not args.stats:
            parser.error("Private timing needs weights and statistics")
        records = read_manifest(args.manifest, "external")
        stats = load_json(args.stats)
        batches = (
            torch.stack([read_input(r, cfg, stats) for r in records[i : i + args.batch]])
            for i in range(0, len(records), args.batch)
        )
    else:
        batches = [torch.rand(args.batch, len(cfg["channels"]), 256, 256)]
    model = frozen(cfg, args.weights, device) if args.weights else build(cfg).to(device).eval()
    print(
        json.dumps(
            dict(benchmark(model, batches, device), synthetic=not bool(args.manifest)), indent=2
        )
    )


if __name__ == "__main__":
    main()

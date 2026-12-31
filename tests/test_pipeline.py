"""Offline CPU checks. All raster values, geometry and weights are generated at run time."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin
from shapely.geometry import LineString, box

from src import CATALOG, save_json
from src.alignment import reference
from src.data import LAYERS, Tiles, fit, limits, read_manifest
from src.evaluate import historical, predict
from src.losses import masked_mse_loss, objective
from src.metrics import metrics, totals
from src.models import build
from src.prepare import audit, block, prepare, rasterize_priors
from src.spatial import holm_adjust
from src.train import validate

torch.set_num_threads(2)


class CoreTests(unittest.TestCase):
    def test_paper_names(self):
        self.assertEqual(
            list(CATALOG),
            [
                "R50-DLv3+",
                "R50-PSP",
                "R50-FPN",
                "R50-U++",
                "MBU-7",
                "EBF-7",
                "EBU-3",
                "EBU-4",
                "EBU-6",
                "EBU-7",
                "EBUC-3",
                "EBUC-7",
                "EBUC-7-OPT",
                "EBU-7-OPT",
                "EBUC-3-SL",
                "EBUC-3-OKD",
                "EBUC-3-FKD",
                "EBUC-3-OFKD",
            ],
        )
        for name, config in CATALOG.items():
            self.assertEqual(name, config["label"])
            if config["teacher"]:
                self.assertIn(config["teacher"], CATALOG)
                self.assertEqual(len(CATALOG[config["teacher"]]["channels"]), 7)

    def test_catalog(self):
        self.assertEqual(len(CATALOG), 18)
        self.assertEqual(len({v["label"] for v in CATALOG.values()}), 18)
        self.assertEqual(
            [len(CATALOG[k]["channels"]) for k in ("EBU-3", "EBU-4", "EBU-6", "EBU-7")],
            [3, 4, 6, 7],
        )
        self.assertEqual(
            [CATALOG[k]["batch_size"] for k in ("EBUC-3", "EBUC-7-OPT", "EBU-7-OPT", "EBUC-3-SL")],
            [4, 64, 32, 32],
        )
        modes = [CATALOG[k] for k in ("EBUC-3-SL", "EBUC-3-OKD", "EBUC-3-FKD", "EBUC-3-OFKD")]
        self.assertEqual(
            [(c["alpha"], c["beta"]) for c in modes], [(0, 0), (0.5, 0), (0, 0.1), (0.5, 0.1)]
        )
        self.assertEqual(
            [c["teacher"] for c in modes], [None, "EBUC-7-OPT", "EBUC-7-OPT", "EBUC-7-OPT"]
        )
        for cfg in CATALOG.values():
            self.assertEqual((cfg["seed"], cfg["input_size"], cfg["center_size"]), (42, 256, 128))

    def test_pooled_rmse_unequal_counts(self):
        # One error of +4 and three errors of -2 give SSE 28 across four pixels.
        a = totals(np.array([1.0]), np.array([5.0]), np.array([True]))
        b = totals(
            np.array([3.0, 4.0, 5.0, 10.0]),
            np.array([1.0, 2.0, 3.0, 99.0]),
            np.array([True] * 3 + [False]),
        )
        z = metrics(a + b)
        self.assertEqual(z["valid_pixels"], 4)
        self.assertAlmostEqual(z["RMSE"], np.sqrt(7))
        self.assertAlmostEqual(z["MAE"], 2.5)
        self.assertAlmostEqual(z["MBE"], -0.5)
        self.assertAlmostEqual(z["R2"], 1 - 28 / 8.75)
        self.assertEqual(z["within_2_fraction"], 0.75)
        self.assertIsNone(metrics(a)["R2"])

    def test_prevent_external_fitting(self):
        with self.assertRaises(ValueError):
            fit([{"city": "Beijing", "split": "train"}], False)
        with self.assertRaises(ValueError):
            fit([{"city": "Tianjin", "split": "validation"}], True)

    def test_mask(self):
        pred = torch.tensor([2.0, 9.0], requires_grad=True)
        loss = masked_mse_loss(pred, torch.zeros(2), torch.tensor([1.0, 0.0]))
        self.assertAlmostEqual(loss.item(), 4.0, places=4)
        loss.backward()
        self.assertEqual(pred.grad[1].item(), 0.0)

    def test_kd_and_rgb(self):
        torch.manual_seed(23)
        teacher = build(CATALOG["EBUC-7-OPT"]).eval().requires_grad_(False)
        student = build(CATALOG["EBUC-3-OFKD"]).eval()
        x = torch.randn(1, 7, 256, 256)
        y = torch.rand(1, 1, 256, 256)
        mask = torch.ones_like(y)
        mask[:, :, :, 100:118] = 0
        with torch.no_grad():
            for key in ("EBUC-3-SL", "EBUC-3-OKD", "EBUC-3-FKD", "EBUC-3-OFKD"):
                cfg = CATALOG[key]
                t = teacher if cfg["teacher"] else None
                total, sup, out, feat = objective(student, x if t else x[:, :3], y, mask, cfg, t)
                self.assertTrue(torch.isfinite(total))
                self.assertEqual(bool(out > 0), bool(cfg["alpha"]))
                self.assertEqual(bool(feat > 0), bool(cfg["beta"]))
                self.assertAlmostEqual(
                    total.item(),
                    sup.item() + cfg["alpha"] * out.item() + cfg["beta"] * feat.item(),
                    places=6,
                )
        with self.assertRaises(ValueError):
            objective(student, x, y, mask, CATALOG["EBUC-3-OKD"], teacher.train())
        with self.assertRaises(ValueError):
            objective(student, x[:, :3], y, mask, CATALOG["EBUC-3-OKD"], teacher.eval())
        total, *_ = objective(student, x, y, mask, CATALOG["EBUC-3-OFKD"], teacher)
        total.backward()
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(any(p.grad is not None for p in student.parameters()))
        self.assertTrue(np.isfinite(validate(student, [(x[:, :3], y, mask)], "cpu", 128)))

    def test_blocks_and_footprints(self):
        self.assertEqual(block(2999, 3000), (0, 1))
        data = []
        for city in ("Tianjin", "Shijiazhuang"):
            for x, split in (
                (0, "train"),
                (0.5, "validation"),
                (1, "validation"),
                (2, "validation"),
            ):
                data.append({"city": city, "split": split, "footprint": box(x, 0, x + 1, 1)})
        for result in audit(data).values():
            self.assertEqual(
                (result["positive_pairs"], result["touch_pairs"], result["strictly_disjoint"]),
                (1, 1, 1),
            )
        np.testing.assert_allclose(holm_adjust([0.03, 0.01, 0.05]), [0.06, 0.03, 0.06])

    def test_priors(self):
        prior = rasterize_priors(
            [(box(0, 0, 5, 5), 9)],
            [(LineString([(8, 0), (8, 20)]), 2)],
            from_origin(0, 20, 1, 1),
            (20, 20),
            all_touched=True,
        )
        self.assertEqual(prior["building_height"].max(), 9)
        self.assertEqual(prior["road_width"].max(), 2)
        self.assertTrue((prior["road_distance"][prior["road_mask"] == 1] == 0).all())


class SyntheticRasters(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.row = {"city": "Tianjin", "key": "generated", "split": "train"}
        rng = np.random.default_rng(7)
        for layer in LAYERS:
            count = 3 if layer == "img" else 1
            n = 256 if layer != "noise" else 100
            arr = rng.random((count, n, n)).astype("float32")
            nodata = None
            if layer == "img":
                arr = (arr * 255).astype("uint8")
            elif layer == "noise":
                arr = arr * 40 + 30
                nodata = -9999
                arr[:, 48:52, 48:52] = nodata
            elif layer == "road_mask":
                arr = (arr > 0.5).astype("uint8")
            path = self.root / (layer + ".tif")
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                dtype=arr.dtype,
                count=count,
                width=n,
                height=n,
                transform=from_origin(0, 1000, 1000 / n, 1000 / n),
                crs="EPSG:32650",
                nodata=nodata,
            ) as ds:
                ds.write(arr)
            self.row[layer] = path

    def test_scales_and_alignment(self):
        stats = fit([self.row], True)
        x, y, m = Tiles([self.row], CATALOG["EBUC-7-OPT"], stats)[0]
        self.assertEqual(tuple(x.shape), (7, 256, 256))
        self.assertEqual(tuple(y.shape), tuple(m.shape))
        self.assertLess(abs(float(x[3].mean())), 1e-5)
        self.assertTrue(torch.all((x[5] == 0) | (x[5] == 1)))
        self.assertFalse(bool(m[0, 128, 128]))
        ref, valid, t, dist = reference(self.row)
        self.assertEqual(ref.shape, (128, 128))
        self.assertEqual(t * (0, 0), (250, 750))
        self.assertFalse(valid[64, 64])
        self.assertTrue(np.isfinite(ref[valid]).all())
        self.assertTrue(np.isfinite(dist[valid]).all())
        truth, pred, keep = historical(
            self.row, np.full((256, 256), 46, np.float32), limits([self.row])
        )
        self.assertEqual(truth.shape, ref.shape)
        np.testing.assert_allclose(pred[keep], 46)
        self.assertFalse(keep[64, 64])

    def test_rgb_only_inference(self):
        stats = {"label_min": 20, "label_max": 80}
        cfg = CATALOG["EBUC-3-FKD"]
        model = build(cfg).eval()
        output = predict(model, cfg, [{"img": self.row["img"]}], stats, "cpu")
        self.assertEqual(output.shape, (1, 256, 256))
        self.assertTrue(np.all((output >= 20) & (output <= 80)))

    def test_native_preparation(self):
        # Use independent synthetic mosaics in two grid blocks.
        settings = {
            "validation_blocks": "blocks.csv",
            "centers": "centers.csv",
            "augmentation_seed": 4,
            "rasters": {},
        }
        for city in ("Tianjin", "Shijiazhuang", "Beijing"):
            settings["rasters"][city] = {name: self.row[name].name for name in LAYERS}
        (self.root / "blocks.csv").write_text(
            "city,east,north\nTianjin,1,0\nShijiazhuang,1,0\n", encoding="utf8"
        )
        centers = "city,x,y\n"
        for city in settings["rasters"]:
            centers += f"{city},500,500\n"
            if city != "Beijing":
                centers += f"{city},3500,500\n"
        (self.root / "centers.csv").write_text(centers, encoding="utf8")
        for name in LAYERS:
            with rasterio.open(self.row[name]) as src:
                profile = src.profile.copy()
                values = np.tile(src.read(), (1, 1, 4))
            profile.update(width=values.shape[2])
            with rasterio.open(self.row[name], "w", **profile) as ds:
                ds.write(values)
        path = self.root / "configuration.json"
        save_json(path, settings)
        prepare(path, self.root / "prepared")
        manifest = self.root / "prepared/tiles.csv"
        self.assertEqual(
            [len(read_manifest(manifest, k)) for k in ("train", "validation", "external")],
            [10, 2, 1],
        )
        self.assertEqual(read_manifest(manifest, "validation")[0]["disjoint"], "1")

    def test_independent_evaluation_paths(self):
        import csv
        from types import SimpleNamespace

        from src import load_json
        from src.evaluate import run

        manifest = self.root / "manifest.csv"
        row = dict(self.row, split="validation", disjoint="1")
        with manifest.open("w", encoding="utf8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        stats = self.root / "scale.json"
        save_json(stats, {"experiment": "EBUC-3-FKD", "label_min": 20.0, "label_max": 80.0})
        checkpoint = self.root / "weights.pth"
        torch.save(build(CATALOG["EBUC-3-FKD"]).state_dict(), checkpoint)
        opts = SimpleNamespace(
            experiment="EBUC-3-FKD",
            manifest=manifest,
            weights=checkpoint,
            stats=stats,
            device="cpu",
            batch=1,
            split="validation",
        )
        for mode in ("archive", "strict", "predict"):
            opts.mode = mode
            opts.out = self.root / mode
            run(opts)
        strict = load_json(self.root / "strict/metrics.json")["groups"]
        archived = load_json(self.root / "archive/metrics.json")["groups"]
        self.assertEqual(strict["disjoint"], strict["pooled"])
        self.assertNotIn("disjoint", archived)
        self.assertEqual(
            sum(strict[f"pooled/road_20_50/zone{i}"]["valid_pixels"] for i in range(3)),
            strict["pooled"]["valid_pixels"],
        )
        with rasterio.open(self.root / "predict/prediction_000000.tif") as ds:
            self.assertEqual(ds.shape, (128, 128))
            self.assertEqual(ds.bounds.left, 250)
        opts.mode = "archive"
        opts.split = "external"
        with self.assertRaises(ValueError):
            run(opts)

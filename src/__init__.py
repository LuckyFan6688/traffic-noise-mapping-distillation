"""Traffic noise mapping experiments."""

import json
from pathlib import Path

CATALOG = json.loads(
    (Path(__file__).resolve().parents[1] / "configs" / "experiments.json").read_text(
        encoding="utf8"
    )
)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")

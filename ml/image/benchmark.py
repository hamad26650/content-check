"""Measure warmed CPU image prediction latency and save an observed JSON result."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ml.image.predictor import ImagePredictor

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    manifest = pd.read_csv(ROOT / "results/tables/image_manifest.csv")
    image = manifest[(manifest.label == "real") & (manifest.split == "train")].iloc[0]
    payload = (ROOT / image.path).read_bytes()
    predictor = ImagePredictor()
    predictor.predict(payload)  # Warm up backend and saliency path.
    elapsed: list[float] = []
    for _ in range(30):
        start = time.perf_counter()
        predictor.predict(payload)
        elapsed.append((time.perf_counter() - start) * 1000)
    result = {
        "device": str(predictor.device),
        "samples": len(elapsed),
        "includes_heatmap": True,
        "mean_ms": float(np.mean(elapsed)),
        "median_ms": float(np.median(elapsed)),
        "p95_ms": float(np.percentile(elapsed, 95)),
    }
    (ROOT / "results/metrics/image_latency.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

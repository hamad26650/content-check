"""Measure real end-to-end predictor latency on held-out dataset messages."""

from __future__ import annotations

import json
import os
import platform
import statistics
import time
from datetime import date

import pandas as pd
import numpy as np

from ml.nlp.predictor import ScamMessagePredictor
from ml.nlp.train import ROOT, split_data


def main() -> None:
    """Measure warm local prediction and LIME explanation latency on test messages."""
    frame = pd.read_csv(ROOT / "data" / "processed" / "text_messages.csv").fillna("")
    _, _, test = split_data(frame)
    indices = np.linspace(0, len(test) - 1, num=min(30, len(test)), dtype=int)
    messages = [str(test.iloc[int(index)]["text"])[:4000] for index in indices]
    predictor = ScamMessagePredictor(explanation_samples=50)
    cold_started = time.perf_counter()
    predictor.predict(messages[0])
    cold_ms = (time.perf_counter() - cold_started) * 1000
    timings: list[float] = []
    for message in messages[1:]:
        started = time.perf_counter()
        predictor.predict(message)
        timings.append((time.perf_counter() - started) * 1000)
    result = {
        "date": date.today().isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
        "sample_count": len(messages),
        "explanation_samples_per_call": predictor.explanation_samples,
        "cold_first_call_ms": cold_ms,
        "warm_mean_ms": statistics.mean(timings),
        "warm_median_ms": statistics.median(timings),
        "warm_p95_ms": float(np.percentile(timings, 95)),
        "latency_includes": [
            "TF-IDF inference",
            "isotonic calibration",
            "category inference",
            "rule signals",
            "LIME local explanations",
        ],
        "test_messages_only": True,
    }
    path = ROOT / "results" / "metrics" / "nlp_latency.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

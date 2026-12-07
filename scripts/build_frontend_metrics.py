"""Export a compact frontend view from the project's saved evaluation artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def load_json(name: str) -> dict[str, Any]:
    path = ROOT / "results" / "metrics" / name
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def load_csv(name: str) -> list[dict[str, str]]:
    path = ROOT / "results" / "tables" / name
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> Path:
    nlp = load_json("nlp_metrics.json")
    url = load_json("url_metrics.json")
    image = load_json("image_metrics.json")
    fusion = load_json("risk_fusion_metrics.json")
    robustness = load_csv("image_robustness.csv")
    nlp_selected = nlp.get("selected_model", {})
    url_selected = url.get("selected", {})
    payload = {
        "source": "Saved project evaluation files under results/metrics and results/tables.",
        "date": nlp.get("date"),
        "nlp": nlp_selected,
        "url": url_selected,
        "image": image,
        "fusion": fusion,
        "robustness": robustness,
        "comparisons": {
            "nlp": load_csv("nlp_model_comparison.csv"),
            "url": load_csv("url_model_comparison.csv"),
            "image": load_csv("image_model_comparison.csv"),
        },
    }
    destination = ROOT / "frontend" / "public" / "research_metrics.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return destination


if __name__ == "__main__":
    print(main().relative_to(ROOT))

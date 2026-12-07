"""Run the complete Task 2 data acquisition and preparation pipeline."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main() -> None:
    """Acquire each source, prepare manifests, and make screenshot fixtures."""
    from ml.forensics.data_prepare import main as prepare_manipulation
    from ml.image.data_prepare import main as prepare_images
    from ml.nlp.data_prepare import main as prepare_text
    from ml.ocr.data_generate import main as generate_screenshots
    from ml.url.data_prepare import main as prepare_urls

    print(f"Task 2 acquisition started: {date.today().isoformat()}", flush=True)
    prepare_text()
    prepare_urls()
    prepare_images()
    generate_screenshots()
    prepare_manipulation()
    print("Task 2 acquisition and preparation complete.", flush=True)


if __name__ == "__main__":
    main()

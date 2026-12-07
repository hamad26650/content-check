"""Build an explicitly synthetic image manipulation evaluation set."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
IMAGE_MANIFEST = ROOT / "data" / "processed" / "image_manifest.csv"
OUTPUT_DIR = ROOT / "data" / "processed" / "manipulation_synthetic"
MANIFEST = ROOT / "results" / "tables" / "manipulation_manifest.csv"


def main() -> None:
    """Generate paired synthetic splices and copy-move edits with masks."""
    if not IMAGE_MANIFEST.is_file():
        raise FileNotFoundError("Run image data preparation before manipulation synthesis.")
    with IMAGE_MANIFEST.open("r", encoding="utf-8", newline="") as stream:
        real_paths = [ROOT / row["path"] for row in csv.DictReader(stream) if row["label"] == "real" and row["split"] == "train"]
    if len(real_paths) < 2:
        raise ValueError("At least two prepared real images are required.")
    rng = random.Random(20261009)
    records: list[dict[str, str]] = []
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for index in range(60):
        base_path = real_paths[index % len(real_paths)]
        other_path = real_paths[(index * 17 + 1) % len(real_paths)]
        with Image.open(base_path) as source:
            base = source.convert("RGB")
        width, height = base.size
        patch_width = max(24, width // rng.randint(4, 7))
        patch_height = max(24, height // rng.randint(4, 7))
        x = rng.randint(0, max(0, width - patch_width))
        y = rng.randint(0, max(0, height - patch_height))
        patch_box = (x, y, x + patch_width, y + patch_height)
        mask = Image.new("L", base.size, 0)
        if index % 2 == 0:
            with Image.open(other_path) as source:
                patch = source.convert("RGB").resize((patch_width, patch_height))
            base.paste(patch, (x, y))
            ImageDraw.Draw(mask).rectangle(patch_box, fill=255)
            kind = "splice"
        else:
            patch = base.crop(patch_box)
            target_x = rng.randint(0, max(0, width - patch_width))
            target_y = rng.randint(0, max(0, height - patch_height))
            base.paste(patch, (target_x, target_y))
            ImageDraw.Draw(mask).rectangle((target_x, target_y, target_x + patch_width, target_y + patch_height), fill=255)
            kind = "copy_move"
        image_file = OUTPUT_DIR / f"synthetic_{index + 1:03d}_{kind}.jpg"
        mask_file = OUTPUT_DIR / f"synthetic_{index + 1:03d}_{kind}_mask.png"
        base.save(image_file, format="JPEG", quality=92, optimize=True)
        mask.save(mask_file, format="PNG", optimize=True)
        records.append({"path": image_file.relative_to(ROOT).as_posix(), "mask_path": mask_file.relative_to(ROOT).as_posix(), "manipulation": kind, "source": "synthetic_evaluation_set", "split": "evaluation_only"})
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps({"images": len(records), "splices": sum(row["manipulation"] == "splice" for row in records), "copy_move": sum(row["manipulation"] == "copy_move" for row in records), "manifest": MANIFEST.relative_to(ROOT).as_posix()}, indent=2))


if __name__ == "__main__":
    main()

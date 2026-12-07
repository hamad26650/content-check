"""Audit prepared datasets, produce summary tables, checksums, and charts."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from report.palette import PALETTE  # noqa: E402

RESULTS = ROOT / "results"
DATA = ROOT / "data" / "processed"
SUMMARY = RESULTS / "tables" / "dataset_summary.csv"
CHECKSUMS = RESULTS / "tables" / "data_checksums.csv"
FIGURES = RESULTS / "figures"
TEXT_CSV = DATA / "text_messages.csv"
URL_CSV = DATA / "urls.csv"
IMAGE_CSV = RESULTS / "tables" / "image_manifest.csv"
SCREENSHOT_CSV = RESULTS / "tables" / "screenshot_manifest.csv"
MANIPULATION_CSV = RESULTS / "tables" / "manipulation_manifest.csv"


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as stream:
        return list(csv.DictReader(stream))


def inventory_rows(dataset: str, rows: Iterable[dict[str, str]], split_key: str, label_key: str, category_key: str) -> list[dict[str, str]]:
    counts: Counter[tuple[str, str, str]] = Counter((row.get(split_key) or "all", row.get(label_key) or "unknown", row.get(category_key) or "unspecified") for row in rows)
    return [{"dataset": dataset, "split": split, "label": label, "category": category, "count": str(count)} for (split, label, category), count in sorted(counts.items())]


def plot_class_balance(text_rows: list[dict[str, str]], url_rows: list[dict[str, str]], image_rows: list[dict[str, str]], screenshot_rows: list[dict[str, str]]) -> None:
    series = {
        "Text": Counter(row["binary_label"] for row in text_rows),
        "URLs": Counter(row["binary_label"] for row in url_rows),
        "Images": Counter(row["label"] for row in image_rows),
        "Screenshots": Counter(row["binary_label"] for row in screenshot_rows),
    }
    labels = list(dict.fromkeys(label for counts in series.values() for label in counts))
    fig, axis = plt.subplots(figsize=(10, 5), facecolor=PALETTE["paper"])
    fig.patch.set_facecolor(PALETTE["paper"])
    axis.set_facecolor(PALETTE["paper"])
    width = 0.8 / max(1, len(labels))
    for index, label in enumerate(labels):
        values = [counts.get(label, 0) for counts in series.values()]
        offset = (index - (len(labels) - 1) / 2) * width
        color = PALETTE["primary"] if index % 2 == 0 else PALETTE["ink"]
        axis.bar([position + offset for position in range(len(series))], values, width=width, color=color, label=label)
    axis.set_xticks(range(len(series)), list(series))
    axis.set_ylabel("Rows")
    axis.set_title("Prepared dataset class balance", loc="left", fontweight="bold")
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(PALETTE["grey_200"])
    axis.grid(axis="y", color=PALETTE["grey_200"], linewidth=0.7)
    axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES / "dataset_class_balance.png", dpi=300, facecolor=PALETTE["paper"])
    plt.close(fig)


def plot_distribution(values: list[int], title: str, x_label: str, filename: str) -> None:
    fig, axis = plt.subplots(figsize=(9, 4.5), facecolor=PALETTE["paper"])
    fig.patch.set_facecolor(PALETTE["paper"])
    axis.set_facecolor(PALETTE["paper"])
    axis.hist(values, bins=35, color=PALETTE["primary"], edgecolor=PALETTE["ink"], linewidth=0.35)
    axis.set_title(title, loc="left", fontweight="bold")
    axis.set_xlabel(x_label)
    axis.set_ylabel("Rows")
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(PALETTE["grey_200"])
    axis.grid(axis="y", color=PALETTE["grey_200"], linewidth=0.7)
    axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=300, facecolor=PALETTE["paper"])
    plt.close(fig)


def file_hash(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_checksums() -> list[dict[str, str]]:
    roots = [ROOT / "data" / "raw", DATA]
    files = [path for base in roots if base.exists() for path in base.rglob("*") if path.is_file()]
    for manifest in (SUMMARY, IMAGE_CSV, SCREENSHOT_CSV, MANIPULATION_CSV, URL_CSV, TEXT_CSV):
        if manifest.is_file():
            files.append(manifest)
    unique_files = sorted(set(files))
    rows = [{"path": path.relative_to(ROOT).as_posix(), "size_bytes": str(path.stat().st_size), "sha256": file_hash(path)} for path in unique_files]
    with CHECKSUMS.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "size_bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_dataset_docs(summary: list[dict[str, str]], checksums: list[dict[str, str]]) -> None:
    counts = Counter()
    for row in summary:
        counts[(row["dataset"], row["label"])] += int(row["count"])
    size_by_path = {row["path"]: int(row["size_bytes"]) for row in checksums}
    sources = [
        ("SMS Spam Collection", "https://archive.ics.uci.edu/dataset/228/sms+spam+collection", "CC BY 4.0", "UCI ZIP; class balance is in the table below", ["data/raw/text/sms-spam-collection.zip"]),
        ("Phishing Email Dataset", "https://huggingface.co/datasets/ansulev/phishing-email-dataset", "LGPL-3.0 (dataset card); source contents include legacy emails", "Public Hugging Face CSV; empty, corrupt, oversized, contact identifiers, and exact/near duplicates are filtered", ["data/raw/text/phishing-email.csv"]),
        ("Hinglish scam text dataset", "https://huggingface.co/datasets/bolewara/hinglish-scam-text-dataset", "CC BY 4.0", "Public JSON source; includes real-source SMS and hand-written examples; duplicates removed and categories rule-assisted", ["data/raw/text/hinglish-scam-text.json"]),
        ("ScamBench category corpus", "https://huggingface.co/datasets/Shouninger/ScamBench", "CC BY-NC 4.0; gated access", "Not downloaded: file access requires accepted account conditions unavailable on this host; categories are rule-assisted on accessible scam data", []),
        ("Financial scams detection dataset", "https://data.mendeley.com/datasets/znsk27yk3h/2", "CC BY 4.0", "Not downloaded: API endpoints returned HTTP 401 without credentials; accessible alternative above is used", []),
        ("PhiUSIIL phishing URL dataset", "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset", "CC BY 4.0", "Official UCI ZIP; normalized, malformed URLs discarded, registered-domain split", ["data/raw/urls/phiusiil.zip"]),
        ("PhishTank verified online feed", "https://data.phishtank.com/data/online-valid.csv", "PhishTank service Data terms; attributed; source conditions apply", "Attempted public CSV feed without an API key; only verified and online entries are retained when accessible", ["data/raw/urls/phishtank_online_valid.csv"]),
        ("Tranco top sites", "https://tranco-list.eu/list/K9Z7W", "Aggregate has mixed upstream provider terms; local research use only", "Top 10,000 domains from the identified latest list converted to HTTPS roots as benign candidates; never visit these URLs", ["data/raw/urls/tranco_K9Z7W.csv"]),
        ("Tiny GenImage", "https://huggingface.co/datasets/TheKernel01/Tiny-GenImage", "CC BY-NC-SA 4.0 (dataset card)", "Hugging Face Dataset Viewer rows API and signed image URLs; balanced 3,000-image CPU/bandwidth subset; three generators in train, Midjourney held out for test; real images split by source split and exact hash", []),
        ("Synthetic screenshot fixtures", "Generated locally by `ml/ocr/data_generate.py`", "Original synthetic fixtures", "Pillow-rendered chat, SMS, and email layouts with generated text/URL ground truth", []),
        ("Synthetic manipulation evaluation", "Generated locally by `ml/forensics/data_prepare.py`", "Synthetic edits over Tiny GenImage real images; source license still applies", "Copy-move and splice transforms with pixel masks; evaluation-only", []),
    ]
    lines = ["# Dataset sources and preparation", "", f"Acquisition and audit date: {date.today().isoformat()} (local date). Downloads are reproducible through `python scripts/acquire_datasets.py`; audit through `python scripts/data_audit.py`. Raw and processed files remain under gitignored `data/`; manifests, audit tables, and figures are committed under `results/`.", "", "## Verified sources", "", "| Dataset | Source | Licence / terms | Preparation and local size |", "|---|---|---|---|"]
    for title, url, license_name, how, raw_paths in sources:
        sizes = [size_by_path[path] for path in raw_paths if path in size_by_path]
        if title == "Tiny GenImage":
            sizes.extend(size for path, size in size_by_path.items() if path.startswith("data/processed/images/"))
        size = f"{sum(sizes):,} bytes" if sizes else "Not acquired / generated locally"
        lines.append(f"| {title} | [{url}]({url}) | {license_name} | {how}; raw download size: {size} |")
    lines.extend(["", "## Observed class balance", "", "Counts come directly from the generated manifests. Text categories are rule-assisted, not source-provided except where the source supplies a binary label. The UCI SMS `spam` label is treated as scam/spam, which includes unsolicited marketing as well as fraud. The email source's `Phishing Email` label is treated as scam and its safe rows as legitimate.", "", "| Dataset | Label | Rows |", "|---|---|---:|"])
    for (dataset, label), count in sorted(counts.items()):
        lines.append(f"| {dataset} | {label} | {count:,} |")
    lines.extend(["", "## Preparation and limitations", "", "- Text uses the unified columns `text`, `binary_label`, `category`, `source`, and `language`. Normalization removes obvious mail header fields and contact addresses/phone numbers; category assignment uses transparent keyword rules. Rule categories are approximate, priority ordered, and default unmatched scams to `other`. ScamBench has a documented real, labelled category schema, but its Hugging Face repository gates file access; no account conditions were accepted and no files were used.", "- English text is inferred from the character set. Roman Urdu and Urdu are omitted because no openly accessible, verified-licence source was prepared in this run.", "- URL records are canonicalized and split using a stable SHA-256 bucket of their registered domain. The UCI labels provide URL examples; Tranco root URLs are benign candidates only and may contain compromised sites or risky subdomains. Same registered domains never cross train/test.", "- Image records use the available generator labels. The benchmark has no subject/category annotation field in its published schema, so `subject_category` is recorded as `not_provided`. One complete source shard may be downloaded by streaming even though only the balanced subset is retained; the subset contains real and AI images and holds out the selected generator entirely.", "- No public manipulation set was used because no candidate's access and licence were verified in this run. The manipulation manifest is explicitly a synthetic evaluation set, not real-world manipulation evidence.", "- Screenshots are generated from generic templates and use reserved `.example.com` URLs; they contain no real people or account data.", "- Phishing URLs and email text are unsafe content. Do not open URLs or render email bodies as HTML. Raw inputs and prepared datasets are excluded from git; tracked manifests contain local relative paths and aggregate labels.", "", "## Checksums and artifacts", "", "SHA-256 checksums and exact local byte sizes are listed in `results/tables/data_checksums.csv`. Prepared class counts are in `results/tables/dataset_summary.csv`; image and screenshot manifests are in `results/tables/`. Figures are 300 dpi PNG files in `results/figures/`.", ""])
    lines.extend(["", "## Source access notes", "", "The Mendeley Data record for a manually labelled English/Bangla financial-scam corpus declares CC BY 4.0 and lists a CSV under 50 KB; its public API returned HTTP 401 without credentials during verification, so it was not downloaded. A public CC BY 4.0 Hugging Face alternative with English and Hindi-English examples was downloaded instead. Hindi-English code-mixed material is not treated as Urdu. ScamBench is documented with its CC BY-NC 4.0 licence, but its Hugging Face files are gated behind account conditions and were not used.", ""])
    (ROOT / "docs" / "DATASETS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Create class summary, required charts, checksums, and source documentation."""
    RESULTS.joinpath("tables").mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    text_rows = read_rows(TEXT_CSV)
    url_rows = read_rows(URL_CSV)
    image_rows = read_rows(IMAGE_CSV)
    screenshot_rows = read_rows(SCREENSHOT_CSV)
    manipulation_rows = read_rows(MANIPULATION_CSV)
    summary_rows = []
    summary_rows += inventory_rows("text", text_rows, "split", "binary_label", "category")
    summary_rows += inventory_rows("urls", url_rows, "split", "binary_label", "source")
    summary_rows += inventory_rows("images", image_rows, "split", "label", "generator")
    summary_rows += inventory_rows("screenshots", screenshot_rows, "source", "binary_label", "category")
    summary_rows += inventory_rows("manipulation_synthetic", manipulation_rows, "split", "manipulation", "source")
    if not summary_rows:
        raise FileNotFoundError("No prepared dataset manifests found; run scripts/acquire_datasets.py first.")
    with SUMMARY.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dataset", "split", "label", "category", "count"])
        writer.writeheader()
        writer.writerows(summary_rows)
    plot_class_balance(text_rows, url_rows, image_rows, screenshot_rows)
    if text_rows:
        plot_distribution([len(row["text"]) for row in text_rows], "Text message length distribution", "Characters per message", "text_length_distribution.png")
    if url_rows:
        plot_distribution([int(row["url_length"]) for row in url_rows], "URL length distribution", "Characters per URL", "url_length_distribution.png")
    if image_rows:
        generator_counts = Counter(row["generator"] for row in image_rows)
        fig, axis = plt.subplots(figsize=(10, 5), facecolor=PALETTE["paper"])
        fig.patch.set_facecolor(PALETTE["paper"])
        axis.set_facecolor(PALETTE["paper"])
        names, counts = zip(*sorted(generator_counts.items()))
        axis.bar(names, counts, color=[PALETTE["primary"] if name != "real" else PALETTE["ink"] for name in names])
        axis.set_title("Prepared images per source generator", loc="left", fontweight="bold")
        axis.set_ylabel("Images")
        axis.tick_params(axis="x", rotation=25)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color(PALETTE["grey_200"])
        axis.grid(axis="y", color=PALETTE["grey_200"], linewidth=0.7)
        axis.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(FIGURES / "images_per_generator.png", dpi=300, facecolor=PALETTE["paper"])
        plt.close(fig)
    checksums = write_checksums()
    write_dataset_docs(summary_rows, checksums)
    print(json.dumps({"summary_rows": len(summary_rows), "checksummed_files": len(checksums), "figures": sorted(path.name for path in FIGURES.glob("*.png")), "summary": SUMMARY.relative_to(ROOT).as_posix(), "checksums": CHECKSUMS.relative_to(ROOT).as_posix(), "documentation": "docs/DATASETS.md"}, indent=2))


if __name__ == "__main__":
    main()

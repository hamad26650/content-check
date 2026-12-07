# Dataset sources and preparation

Acquisition and audit date: 2026-10-09 (local date). Downloads are reproducible through `python scripts/acquire_datasets.py`; audit through `python scripts/data_audit.py`. Raw and processed files remain under gitignored `data/`; manifests, audit tables, and figures are committed under `results/`.

## Verified sources

| Dataset | Source | Licence / terms | Preparation and local size |
|---|---|---|---|
| SMS Spam Collection | [https://archive.ics.uci.edu/dataset/228/sms+spam+collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | CC BY 4.0 | UCI ZIP; class balance is in the table below; raw download size: 203,415 bytes |
| Phishing Email Dataset | [https://huggingface.co/datasets/ansulev/phishing-email-dataset](https://huggingface.co/datasets/ansulev/phishing-email-dataset) | LGPL-3.0 (dataset card); source contents include legacy emails | Public Hugging Face CSV; empty, corrupt, oversized, contact identifiers, and exact/near duplicates are filtered; raw download size: 52,034,604 bytes |
| Hinglish scam text dataset | [https://huggingface.co/datasets/bolewara/hinglish-scam-text-dataset](https://huggingface.co/datasets/bolewara/hinglish-scam-text-dataset) | CC BY 4.0 | Public JSON source; includes real-source SMS and hand-written examples; duplicates removed and categories rule-assisted; raw download size: 472,689 bytes |
| ScamBench category corpus | [https://huggingface.co/datasets/Shouninger/ScamBench](https://huggingface.co/datasets/Shouninger/ScamBench) | CC BY-NC 4.0; gated access | Not downloaded: file access requires accepted account conditions unavailable on this host; categories are rule-assisted on accessible scam data; raw download size: Not acquired / generated locally |
| Financial scams detection dataset | [https://data.mendeley.com/datasets/znsk27yk3h/2](https://data.mendeley.com/datasets/znsk27yk3h/2) | CC BY 4.0 | Not downloaded: API endpoints returned HTTP 401 without credentials; accessible alternative above is used; raw download size: Not acquired / generated locally |
| PhiUSIIL phishing URL dataset | [https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) | CC BY 4.0 | Official UCI ZIP; normalized, malformed URLs discarded, registered-domain split; raw download size: 15,376,007 bytes |
| PhishTank verified online feed | [https://data.phishtank.com/data/online-valid.csv](https://data.phishtank.com/data/online-valid.csv) | PhishTank service Data terms; attributed; source conditions apply | Attempted public CSV feed without an API key; only verified and online entries are retained when accessible; raw download size: 13,227,010 bytes |
| Tranco top sites | [https://tranco-list.eu/list/K9Z7W](https://tranco-list.eu/list/K9Z7W) | Aggregate has mixed upstream provider terms; local research use only | Top 10,000 domains from the identified latest list converted to HTTPS roots as benign candidates; never visit these URLs; raw download size: 22,610,397 bytes |
| Tiny GenImage | [https://huggingface.co/datasets/TheKernel01/Tiny-GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) | CC BY-NC-SA 4.0 (dataset card) | Hugging Face Dataset Viewer rows API and signed image URLs; balanced 3,000-image CPU/bandwidth subset; three generators in train, Midjourney held out for test; real images split by source split and exact hash; raw download size: 127,972,698 bytes |
| Synthetic screenshot fixtures | [Generated locally by `ml/ocr/data_generate.py`](Generated locally by `ml/ocr/data_generate.py`) | Original synthetic fixtures | Pillow-rendered chat, SMS, and email layouts with generated text/URL ground truth; raw download size: Not acquired / generated locally |
| Synthetic manipulation evaluation | [Generated locally by `ml/forensics/data_prepare.py`](Generated locally by `ml/forensics/data_prepare.py`) | Synthetic edits over Tiny GenImage real images; source license still applies | Copy-move and splice transforms with pixel masks; evaluation-only; raw download size: Not acquired / generated locally |

## Observed class balance

Counts come directly from the generated manifests. Text categories are rule-assisted, not source-provided except where the source supplies a binary label. The UCI SMS `spam` label is treated as scam/spam, which includes unsolicited marketing as well as fraud. The email source's `Phishing Email` label is treated as scam and its safe rows as legitimate.

| Dataset | Label | Rows |
|---|---|---:|
| images | ai | 1,500 |
| images | real | 1,500 |
| manipulation_synthetic | copy_move | 30 |
| manipulation_synthetic | splice | 30 |
| screenshots | legit | 24 |
| screenshots | scam | 24 |
| text | legit | 15,194 |
| text | scam | 6,462 |
| urls | legit | 144,845 |
| urls | phishing | 166,228 |

## Preparation and limitations

- Text uses the unified columns `text`, `binary_label`, `category`, `source`, and `language`. Normalization removes obvious mail header fields and contact addresses/phone numbers; category assignment uses transparent keyword rules. Rule categories are approximate, priority ordered, and default unmatched scams to `other`. ScamBench has a documented real, labelled category schema, but its Hugging Face repository gates file access; no account conditions were accepted and no files were used.
- English text is inferred from the character set. Roman Urdu and Urdu are omitted because no openly accessible, verified-licence source was prepared in this run.
- URL records are canonicalized and split using a stable SHA-256 bucket of their registered domain. The UCI labels provide URL examples; Tranco root URLs are benign candidates only and may contain compromised sites or risky subdomains. Same registered domains never cross train/test.
- Image records use the available generator labels. The benchmark has no subject/category annotation field in its published schema, so `subject_category` is recorded as `not_provided`. One complete source shard may be downloaded by streaming even though only the balanced subset is retained; the subset contains real and AI images and holds out the selected generator entirely.
- No public manipulation set was used because no candidate's access and licence were verified in this run. The manipulation manifest is explicitly a synthetic evaluation set, not real-world manipulation evidence.
- Screenshots are generated from generic templates and use reserved `.example.com` URLs; they contain no real people or account data.
- Phishing URLs and email text are unsafe content. Do not open URLs or render email bodies as HTML. Raw inputs and prepared datasets are excluded from git; tracked manifests contain local relative paths and aggregate labels.

## Checksums and artifacts

SHA-256 checksums and exact local byte sizes are listed in `results/tables/data_checksums.csv`. Prepared class counts are in `results/tables/dataset_summary.csv`; image and screenshot manifests are in `results/tables/`. Figures are 300 dpi PNG files in `results/figures/`.


## Source access notes

The Mendeley Data record for a manually labelled English/Bangla financial-scam corpus declares CC BY 4.0 and lists a CSV under 50 KB; its public API returned HTTP 401 without credentials during verification, so it was not downloaded. A public CC BY 4.0 Hugging Face alternative with English and Hindi-English examples was downloaded instead. Hindi-English code-mixed material is not treated as Urdu. ScamBench is documented with its CC BY-NC 4.0 licence, but its Hugging Face files are gated behind account conditions and were not used.

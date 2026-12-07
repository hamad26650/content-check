# User guide

## Start the local app

Install Python 3.11+, Node.js 20+ and GNU Make. From the repository root run `make setup`, `make data`, `make train`, then `make serve`; visit `http://127.0.0.1:5173`. The data and training steps may require internet and substantial CPU time. For a presentation on a prepared machine, use `bash scripts/demo.sh` or `scripts/demo.ps1` after setup; demo examples are synthetic.

## Analyze content

1. Open **Analyze** and select a type, or choose the combined mode.
2. Paste message/email text, enter a URL, or drop an image/screenshot into its upload area. Combined mode accepts all available inputs together.
3. Wait for the pipeline steps to finish. If an upload is rejected, check its type and size and try again.
4. Read the overall risk score alongside per-module results. In screenshots, OCR text and extracted URLs are displayed as model observations.
5. Follow recommendations by independently checking with a trusted source. Use the uncertainty notes to understand missing or weak signals.
6. Download a PDF if needed. History is opt-in: choose Save, and delete saved entries when they are no longer needed.

## Model insights

The Insights page summarizes saved research metrics. Dataset split metrics do not predict every live decision. The evaluation CSVs and limitations docs preserve the evaluation scope and failure details.

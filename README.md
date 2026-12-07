# Content Check

**Before You Trust It, Check It.**

Content Check is an explainable, multi-input risk assessment application for suspicious messages, emails, URLs, images, and screenshots. It combines specialized machine-learning and extraction modules, then presents the available evidence, uncertainty, and practical next steps in one interface.

## Contents

- [What it does](#what-it-does)
- [How the system works](#how-the-system-works)
- [Project structure](#project-structure)
- [Run the application](#run-the-application)
- [Use the application](#use-the-application)
- [API reference](#api-reference)
- [Models and evaluation](#models-and-evaluation)
- [Performance and security](#performance-and-security)
- [Data and reproducibility](#data-and-reproducibility)
- [Privacy and responsible use](#privacy-and-responsible-use)
- [Testing and quality checks](#testing-and-quality-checks)
- [Configuration and troubleshooting](#configuration-and-troubleshooting)
- [Documentation and generated outputs](#documentation-and-generated-outputs)

## What it does

- **Messages:** estimates scam likelihood, classifies available scam categories, and highlights signal phrases.
- **Email:** analyzes message wording and available header and link information.
- **URLs:** estimates phishing risk from lexical and structural URL features. The service does not visit the submitted address.
- **Images:** estimates AI-generated versus real-image likelihood and displays model-attribution visualizations where supported.
- **Screenshots:** extracts visible text with OCR, identifies candidate links, and routes available content through relevant analyzers.
- **Combined checks:** accepts available text, URL, image, and screenshot inputs in one request and explains which signals contributed.
- **Results:** reports an overall heuristic risk score, individual module outputs, contributing factors, uncertainty notes, and recommendations.
- **Reports and history:** produces an on-demand PDF. Saving to the local history database is an explicit user action; saved items can be deleted.
- **Model insights:** exposes evaluation results and limitations so model outputs can be interpreted in context.

Scores are probabilities or heuristic risk indicators produced by the evaluated models and fusion rules. They should not be treated as proof or as universally calibrated probabilities.

## How the system works

```mermaid
flowchart LR
    U[User input] --> V[Validation and normalization]
    V --> T[Text and email analysis]
    V --> L[Lexical URL analysis]
    V --> I[Image authenticity analysis]
    V --> O[OCR and screenshot extraction]
    T --> F[Risk combination and explanations]
    L --> F
    I --> F
    O --> F
    F --> R[Results, guidance, optional PDF]
    R --> H[Optional local history save]
```

The web client is built with React, TypeScript, Vite, Tailwind CSS, and Recharts. It calls a versioned FastAPI service. The backend validates and normalizes input, invokes the available models, and combines module outputs. SQLite history is local and opt-in. Module availability and model details are returned by the API rather than inferred from the interface.

### Analysis modules

| Module | Main approach | Key interpretation note |
|---|---|---|
| Scam message | TF-IDF features with a calibrated linear SVM; rule-assisted phrase explanations | Phrase highlights show model/rule signals and do not prove malicious intent. |
| Email | Header and body parsing plus message and URL analysis | Incomplete or forwarded headers reduce the information available. |
| URL | XGBoost using lexical and structural features, with a separate domain-aware calibration split | The service performs no browsing, DNS reputation lookup, or destination ownership check. |
| Image | Compact convolutional model for AI/real-image classification | Generalization to unseen generators and transformations is limited. |
| Screenshot | OCR, text and URL extraction, followed by relevant module analyses | OCR output can omit, reorder, or misread content. |
| Risk engine | Combines available signals and ranks contributing factors | It is a heuristic decision-support score, not a universal calibrated risk probability. |

See the [NLP model card](docs/MODEL_CARD_NLP.md), [URL model card](docs/MODEL_CARD_URL.md), [image model card](docs/MODEL_CARD_IMAGE.md), and [forensics model card](docs/MODEL_CARD_FORENSICS.md) for training details and evaluation scope.

## Project structure

This repository is organized by runtime, model family, and project output. The entries below describe the main tracked directories; downloaded datasets, temporary caches, and local environments are intentionally omitted.

```text
Project U. A. E/
├── backend/                         FastAPI service and backend tests
│   ├── app/
│   │   ├── api/v1.py                Versioned analysis, health, history, and report endpoints
│   │   ├── core/                    Risk combination, HTTP middleware, and risk weights
│   │   ├── schemas/api.py            Validated request and response data models
│   │   ├── services/                Model loading, upload validation, opt-in history, PDF reports
│   │   ├── main.py                  FastAPI application setup, CORS, lifecycle, and errors
│   │   └── __main__.py              Python module entry point
│   ├── tests/                       API and risk-engine tests
│   ├── Dockerfile                   Backend container definition
│   └── history.db                   Local SQLite history file when created during use
├── frontend/                        Browser application (React + TypeScript + Vite)
│   ├── src/
│   │   ├── App.tsx                  Pages, navigation, analysis forms, and result views
│   │   ├── App.css, index.css        Component and global styles
│   │   ├── components/               Shared UI components, including the error boundary
│   │   └── main.tsx                 Frontend entry point
│   ├── public/                      Favicon, research metrics, and synthetic sample assets
│   ├── e2e/                          Playwright presentation and responsive browser tests
│   ├── package.json                  Frontend scripts and npm dependencies
│   ├── vite.config.ts                Vite development server and local API proxy
│   └── Dockerfile                    Frontend container definition
├── ml/                              Inference, training, and evaluation code
│   ├── nlp/                         Scam-message features, predictor, training, and artifacts
│   ├── url/                         URL feature extraction, predictor, and artifacts
│   ├── image/                       Image model, preprocessing, predictor, and artifacts
│   ├── ocr/                          OCR reader and synthetic OCR data utilities
│   ├── forensics/                    Image-manipulation analysis
│   └── screenshot_pipeline.py        OCR plus message, URL, image, and risk-signal orchestration
├── data/                            Dataset workspace; raw and processed data are local/ignored
├── results/
│   ├── metrics/                      Saved model, API, performance, security, and evaluation metrics
│   ├── tables/                       CSV evaluation outputs, manifests, and test matrix
│   └── figures/                      Generated model and system evaluation plots
├── docs/                            API, dataset, model-card, design, ethics, and user documentation
│   ├── screenshots/                  See the sibling Screenshots folder for UI and QA captures
│   └── sus_questionnaire.md          SUS-style questionnaire template
├── scripts/                         Setup, dataset acquisition, demo, evaluation, and report utilities
├── tests/                            Shared Python tests for data, models, and pipelines
├── report/
│   ├── build_report.py               Academic report generator
│   ├── build_presentation.py         Slide deck generator
│   ├── figures/                      Report diagrams and screenshots
│   └── output/                       Generated PDF, DOCX, and PowerPoint deliverables
├── requirements.txt                 Python dependencies
├── Makefile                         Common setup, evaluation, serve, and report commands
├── docker-compose.yml               Local frontend/backend container orchestration
├── AGENTS.md                        Repository contribution and project instructions
├── DECISIONS.md                     Architecture and implementation decision log
├── PROGRESS.md                      Task history and verification record
└── README.md                         Project overview and user/developer guide
```

### Where to look for common changes

| If you want to change… | Start here |
|---|---|
| A page, navigation item, or analysis form | `frontend/src/App.tsx` |
| Colors, layout, responsiveness, and interaction styling | `frontend/src/App.css` and `frontend/src/index.css` |
| API route behavior or request validation | `backend/app/api/v1.py` and `backend/app/schemas/api.py` |
| Risk score combination or weights | `backend/app/core/risk_engine.py` and `backend/app/core/risk_weights.yaml` |
| Model inference | The relevant `ml/nlp/`, `ml/url/`, `ml/image/`, `ml/ocr/`, or `ml/forensics/` directory |
| Screenshot processing order | `ml/screenshot_pipeline.py` |
| Saved evaluation numbers and plots | `results/metrics/`, `results/tables/`, and `results/figures/` |
| Browser tests | `frontend/e2e/` |
| API and model tests | `backend/tests/` and the root `tests/` directory |
| Report or presentation source/output | `report/` |
| One-command local launch | `scripts/demo.ps1` (Windows) or `scripts/demo.sh` (macOS/Linux) |

## Run the application

### Requirements

- Python 3.11 or newer
- Node.js 20 or newer and npm
- GNU Make for the short `make` commands (optional on Windows)
- Git LFS for cloning/pulling the large optional transformer checkpoint when it is stored through Git LFS
- Internet access only for initial dependency installation and optional dataset acquisition

Small inference artifacts are included so the application can run without downloading research datasets or retraining. A GPU is not required; the saved reference measurements were made on CPU.

### Windows PowerShell: one-command demo

From the repository root:

```powershell
.\scripts\demo.ps1
```

The script checks or installs missing Python and frontend dependencies, starts the API and Vite development server, waits for both health checks, opens `http://127.0.0.1:5173`, and stays active until you press **Ctrl+C**. If PowerShell blocks local scripts, allow execution for this terminal session only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\demo.ps1
```

To prepare dependencies explicitly before presenting:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
npm ci --prefix frontend
.\scripts\demo.ps1
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
make setup
bash scripts/demo.sh
```

Open `http://127.0.0.1:5173`. The demo script stops its service process when you press **Ctrl+C**.

### Start the services manually

Run from the repository root. In one terminal start both services with:

```bash
python scripts/serve.py
```

Alternatively, run the API and frontend separately:

```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

```bash
npm --prefix frontend run dev -- --host 127.0.0.1
```

The frontend is at `http://127.0.0.1:5173`, the API health endpoint is at `http://127.0.0.1:8000/api/v1/health`, and interactive API documentation is at `http://127.0.0.1:8000/docs`.

### Optional data preparation and model training

Dataset preparation and training are reproducibility workflows, not prerequisites for starting the app. They can take substantial time, require network access, and must follow the source dataset terms. Review [Dataset documentation](docs/DATASETS.md) before acquisition.

```bash
make data       # acquire/prepare datasets and write audit/manifests
make train      # run the model training/evaluation commands defined in Makefile
```

On Windows without GNU Make, inspect the `data` and `train` targets in [`Makefile`](Makefile) and run their commands from an activated project virtual environment. Do not run training merely to start the website; tracked inference artifacts are supplied for the prepared local app.

## Use the application

1. Choose the content type that matches what you received, or use the combined workflow when several inputs are available.
2. Paste message/email text, enter an HTTP(S) URL, or choose an image or screenshot. Uploads support common raster image formats and are subject to size and decoded-pixel limits.
3. Submit the check and wait for the applicable analysis steps. A failed or unavailable module is surfaced rather than silently replaced with a fabricated result.
4. Read the overall risk level together with each moduleâ€™s probability, explanation, factor contribution, and uncertainty note. Missing modules mean less evidence was evaluated.
5. Use recommendations as prompts for independent verification. Locate official contact details yourself instead of following a suspicious messageâ€™s links or phone numbers.
6. Download a PDF if needed. Results are not added to local history unless you explicitly select **Save**. Saved records can be deleted from the History page.

For a user-facing walkthrough, see the [User Guide](docs/USER_GUIDE.md). Synthetic image and screenshot files under `frontend/../../../Screenshots/Input_Samples/` are test fixtures, not real customer examples.

## API reference

Base path: `/api/v1`. OpenAPI, Swagger UI, and ReDoc are served at `/openapi.json`, `/docs`, and `/redoc` while the backend is running. Request/response examples, validation limits, errors, and rate limiting are documented in [`docs/API.md`](docs/API.md).

| Method | Endpoint | Input | Purpose |
|---|---|---|---|
| `GET` | `/health` | None | Service readiness and module availability |
| `GET` | `/models` | None | Model metadata, available modules, and limitations |
| `POST` | `/analyze/text` | JSON `{"text":"..."}` | Message scam probability and explanation signals |
| `POST` | `/analyze/email` | JSON `{"text":"headers and body"}` | Email parsing, text and link analysis |
| `POST` | `/analyze/url` | JSON `{"url":"https://..."}` | Lexical phishing risk estimate |
| `POST` | `/analyze/image` | Multipart `file` | Image origin estimate and supported visual analysis |
| `POST` | `/analyze/screenshot` | Multipart `file` | OCR and screenshot analysis pipeline |
| `POST` | `/analyze/combined` | Multipart optional `text`, `url`, `image`, `screenshot` | Combined assessment over the supplied inputs |
| `POST` | `/report/pdf` | JSON `{"result":{...}}` | Generate a PDF from an analysis result |
| `POST` | `/history` | JSON `{"save":true,"result":{...}}` | Explicitly save a result to local SQLite |
| `GET` | `/history` | None | List locally saved analyses |
| `DELETE` | `/history/{record_id}` | None | Permanently delete one saved record |

Example text-analysis request:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze/text \
  -H "Content-Type: application/json" \
  -d '{"text":"Your account will be suspended. Send your OTP to verify."}'
```

The captured example response from a real local model run is saved at [`results/metrics/api_sample_text_response.json`](results/metrics/api_sample_text_response.json). It is one synthetic example, not a representative performance estimate.

## Models and evaluation

The following figures are copied from the saved local evaluation artifacts in `results/metrics/`. They describe the specific splits and constructed cases listed here; they are not claims of deployment performance.

| Evaluation | Saved result | Scope |
|---|---:|---|
| Message detector, macro-F1 | **0.9827** | Calibrated linear SVM; 4,332 held-out test messages from the recorded split |
| URL detector, F1 | **0.9415** | Selected calibrated XGBoost; 54,924 test URLs with zero registered-domain overlap against training |
| Image detector, in-distribution F1 | **0.9089** | Held-out test samples from represented generators |
| Image detector, cross-generator F1 | **0.5768** | 600 samples from the fully held-out generator; substantial generalization drop |
| Combined end-to-end risk accuracy | **0.6406** | 64 constructed mixed-modality cases; macro-F1 **0.6363** |

The image cross-generator result is about 33.2 percentage points below its in-distribution F1. It is a central limitation: image-origin predictions can be unreliable for unseen generators. The combined scenario set mixes synthetic text/screenshots and labeled held-out images; it is not an independent user study or field trial. Its confusion matrix, per-case predictions, labels, and detailed metric note are in [`results/metrics/e2e_metrics.json`](results/metrics/e2e_metrics.json) and [`results/tables/e2e_results.csv`](results/tables/e2e_results.csv).

Risk-fusion selection was based on a small 24-scenario comparison, not a broad population validation. The measured comparison and decision rationale are recorded in [`results/metrics/risk_fusion_metrics.json`](results/metrics/risk_fusion_metrics.json), [`results/tables/risk_fusion_comparison.csv`](results/tables/risk_fusion_comparison.csv), and [`docs/API.md`](docs/API.md).

### Performance snapshot

Saved single-process loopback measurements are in [`results/metrics/performance.json`](results/metrics/performance.json). The reference host had 8 logical CPU cores and no CUDA GPU. Endpoint samples contain five requests per route; latency varies by hardware, model warm-up, OCR, and concurrent load.

| Workload | p50 | p95 | Notes |
|---|---:|---:|---|
| Text analysis | 26 ms | 44 ms | Five local requests |
| URL analysis | 21 ms | 26 ms | Five local requests |
| Image analysis | 389 ms | 433 ms | Five local requests |
| Screenshot analysis | 1,921 ms | 2,788 ms | Includes OCR and routed checks |
| Combined analysis | 2,496 ms | 3,011 ms | Combined local pipeline |
| URL load at 10 simultaneous users | 307 ms | 467 ms | 20 requests; 25.84 requests/second |
| URL load at 50 simultaneous users | 1,534 ms | 1,847 ms | 50 requests; 25.49 requests/second |

These are local observations from one run, not a service-level guarantee or a multi-worker/remote production benchmark. GPU comparison was unavailable on the reference host. The full artifact includes endpoint status counts, memory observations, workload details, and environment notes.

## Performance and security

The API applies input limits, file-type/content checks, request identifiers, structured errors, and a process-local rate limit. Current defaults documented in [`docs/API.md`](docs/API.md) include a 15 MiB image upload limit, a 40-million-pixel decoded image limit, 20,000 characters of text, and 8,000 characters in a URL. The default process-local limiter is 120 requests per client per 60 seconds; multi-worker deployments require a shared gateway limiter.

Local abuse/injection checks are recorded in [`results/metrics/security.json`](results/metrics/security.json). They are scoped to this local application and do not replace a security review, dependency audit, penetration test, or deployment hardening. Do not expose the development server directly to the public internet.

## Data and reproducibility

Dataset sources, licenses and terms, access dates, cleaning, split strategy, checksums, and known coverage gaps are documented in [`docs/DATASETS.md`](docs/DATASETS.md). Downloaded and prepared datasets are ignored by Git; manifests and summary metrics are tracked under `results/`. If the large DistilBERT checkpoint is delivered via Git LFS, install Git LFS and run `git lfs pull` after cloning. Without that optional comparison checkpoint, the compact tracked inference artifacts remain available; model availability is reported by the API.

The saved experiments record seeds and split details in their JSON/CSV artifacts. Message and URL evaluation includes held-out test splits; the URL split separates registered domains. The image cross-generator experiment holds one image generator out of training. Avoid comparing metrics across tasks as if they came from one common test population.

## Privacy and responsible use

- Analysis requests are processed by the local backend. Uploads are held in memory or temporary request handling and are not saved as analysis history by default.
- History is stored only after an explicit save action. It is stored in local SQLite and can be deleted from the interface or API.
- Avoid entering secrets, passwords, one-time codes, private correspondence, financial details, or information you are not authorized to process.
- URL analysis uses URL features and does not visit the destination. It cannot tell you whether a site is currently online, owned by a specific party, or safe to open.
- Model output can be wrong, biased, poorly calibrated, or sensitive to language, culture, generator, compression, edits, and new attack patterns.
- OCR may miss or alter small, blurry, low-contrast, stylized, or non-English text. Extracted links and entities should be verified against the source.
- Use independent trusted channels before sending money, sharing credentials, opening attachments, or making consequential decisions.

This application is **not** a legal opinion, forensic certification, fraud determination, or substitute for professional review. Read [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) and the model cards before interpreting results.

## Testing and quality checks

From the repository root:

```bash
make test
```

This runs Python tests, Vitest, ESLint, and the production TypeScript/Vite build. Playwright tests use the running local services and Chromium:

```bash
# Terminal 1: start API and frontend
python scripts/serve.py

# Terminal 2:
cd frontend
npm ci
npx playwright install chromium
npm run test:e2e -- --workers=1
```

Core commands can also be run separately:

```bash
python -m pytest
python -m ruff check .
npm --prefix frontend test
npm --prefix frontend run lint
npm --prefix frontend run build
```

The saved visual QA summary is [`results/metrics/visual_qa.json`](results/metrics/visual_qa.json). Browser captures are under [`Screenshots/UI/`](Screenshots/UI/), including route screenshots at 1920Ã—1080, 1366Ã—768, and 390Ã—844. A stored Lighthouse accessibility score is an audit snapshot of the local run, not a guarantee for every browser, future revision, or deployment.

## Configuration and troubleshooting

| Setting / check | Details |
|---|---|
| Frontend URL | `http://127.0.0.1:5173` |
| API URL | `http://127.0.0.1:8000`; frontend development proxy exposes `/api/v1` |
| API CORS | Set `AUTHENTICITY_CORS_ORIGINS` to comma-separated origins when using a different local origin |
| API readiness | Open `http://127.0.0.1:8000/api/v1/health` and confirm expected modules are available |
| Frontend dependencies | Run `npm ci --prefix frontend` |
| Python dependencies | Activate `.venv`, then run `python -m pip install -r requirements.txt` |
| Port already in use | Stop the existing process using port 8000 or 5173 before starting another copy |
| Missing model | Check `/api/v1/models`, the relevant `ml/*/artifacts/` directory, and the corresponding model card |
| Missing LFS weights | Install Git LFS and run `git lfs pull`; small non-LFS models may continue to work without the transformer comparison model |
| Screenshot text quality | Check OCR runtime availability and image clarity; see `docs/SCREENSHOT_PIPELINE.md` |

Docker configuration is provided in `docker-compose.yml`; container execution depends on Docker being installed and was not part of the local browser run recorded in project metrics.

## Documentation and generated outputs

- [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) â€” walkthrough for checking content and interpreting results.
- [`docs/API.md`](docs/API.md) â€” endpoint schemas, request/response behavior, limits, and an inference example.
- [`docs/DATASETS.md`](docs/DATASETS.md) â€” dataset sourcing, preparation, licensing notes, and audit details.
- [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) â€” scope, model risks, and responsible use.
- [`docs/SCREENSHOT_PIPELINE.md`](docs/SCREENSHOT_PIPELINE.md) â€” OCR/screenshot pipeline design and evaluation.
- [`docs/MODEL_CARD_NLP.md`](docs/MODEL_CARD_NLP.md), [`docs/MODEL_CARD_URL.md`](docs/MODEL_CARD_URL.md), [`docs/MODEL_CARD_IMAGE.md`](docs/MODEL_CARD_IMAGE.md), and [`docs/MODEL_CARD_FORENSICS.md`](docs/MODEL_CARD_FORENSICS.md) â€” model-specific evidence and limitations.
- `results/metrics/` â€” machine-readable model, API, security, performance, and evaluation results.
- `results/tables/` and `results/figures/` â€” detailed result tables and generated charts.
- `report/output/Project_Report.pdf` and `report/output/Presentation.pptx` â€” prepared project report and presentation.

## Project identity placeholders

Use `[Student Name]`, `[Student ID]`, `[Supervisor]`, `[University]`, and `[Semester-Year]` in submission materials where needed. No personal or institutional identity is required to run the application.

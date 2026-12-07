# Decisions and constraints

## Initial setup

- The workspace is the `Project U. A. E` directory inside the provided working folder; the parent folder contains unrelated reference material.
- The implementation follows the requested Task 1 scope: repository policies, directory layout, environment diagnostics, and design tokens. The broader product modules will be implemented in later tasks.
- Environment checks report availability without assuming a GPU, Kaggle credentials, network access, or Tesseract. RapidOCR with ONNX Runtime CPU inference is the OCR fallback when the Tesseract executable is missing.
- The diagnostic's connectivity probe is a short HTTPS request and records the observed outcome; failure is an environment constraint, not a fabricated result.
- No dataset or model metrics have been created or claimed at this stage.
- The observed host has no CUDA device, Kaggle credentials, or Tesseract. The project uses CPU inference and RapidOCR as its OCR path; any model training must use a small subset and limited epochs.
- Python dependencies are pinned in `requirements.txt`; the frontend manifest also pins direct package versions.

## Task 2 — Dataset acquisition and preparation

- The host has no CUDA device and the Tiny GenImage image URLs were rate-limited; the prepared subset is therefore 3,000 balanced images. Train AI generators are ADM, BigGAN, and GLIDE; Midjourney is held out for cross-generator testing. Source image bytes are normalized to JPEG before hashing so the exact-duplicate check covers the prepared pixels.
- The local Hugging Face `datasets`/PyArrow import was blocked by Windows application control. The official Hugging Face Dataset Viewer API and its signed image URLs were used instead; images are streamed into the curated subset.
- ScamBench files required gated account conditions and the CC BY 4.0 Mendeley financial-scam data endpoint returned HTTP 401. The accessible CC BY 4.0 Hinglish dataset supplements UCI SMS and the LGPL-3.0 email dataset; categories are rule-assisted and limitations are documented. Its Hindi-English examples are not Urdu, so no Urdu claim is made.
- PhishTank's public verified-online feed was reachable and used with the source attribution/terms recorded in `docs/DATASETS.md`; OpenPhish was not selected because its public feed terms restrict product use without written consent. Tranco contributes top-10,000 hostnames from identified list K9Z7W as benign candidates; those candidate sites may include compromised domains.
- No public image-manipulation set with verifiable access and licence was prepared. The secondary set is 60 synthetic edits made from licensed-source real images, with pixel masks, and is evaluation-only.
- The host's observed download rate was low, so image volume is deliberately below the suggested 20,000–60,000 range. The full image source was not downloaded; only the balanced subset is retained. Raw/prepared inputs stay gitignored; source attribution, row manifests, checksums and summary figures are tracked.

## Task 3 — Scam-message NLP

- The host reports no CUDA device. Pinned CPU-only PyTorch 2.6.0 was used for a two-head DistilBERT run: 1,200 train rows, 400 validation rows, two epochs, 96-token maximum, batch 16; its saved model is a comparison artifact. RoBERTa-base was not fine-tuned because the machine is CPU-only.
- TF-IDF baselines combine word and character n-grams. A three-value C search for Logistic Regression and Linear SVM, plus a bounded 6,000-row Random Forest, is selected using validation macro-F1. Linear SVM C=0.5 is the packaged binary model. Its validation decision scores are isotonic calibrated; the separate category probabilities and DistilBERT scores are not calibrated.
- DistilBERT underperformed the selected TF-IDF baseline on the same full test split; the baseline remains the default inference artifact. The DistilBERT category head is weak on these sparse, rule-assisted category labels. These results are retained for transparency.
- Split seed 41 uses a source-mixed stratified row split. It does not test future campaigns or unseen data sources, and category labels are heuristic. Performance may therefore overstate generalization; this is documented in the model card.
- LIME local token attributions plus deterministic suspicious-signal spans form the merged explanation. The latency file reports full local inference plus LIME using 50 perturbations per call; default inference uses 200 perturbations, so the benchmark does not represent the default's complete explanation cost.
- The CPU DistilBERT full-test binary macro-F1 was 0.9256 and its rule-labelled category macro-F1 was 0.2407, below the calibrated TF-IDF pipeline. The selected TF-IDF model therefore remains the packaged predictor; the DistilBERT encoder and heads are retained as the requested evaluated comparison.

## Task 4 — URL phishing risk

- XGBoost, LightGBM, and SHAP were available as pinned CPU packages and installed. No GPU was available, so URL model comparison and final fit use a deterministic balanced 60,000-row sample of the 256,149-row training partition; evaluation uses all 54,924 held-out rows.
- Training/test and GroupKFold validation partitions are registered-domain-disjoint. A separate GroupShuffleSplit subset calibrates the chosen model. Isotonic calibration was applied as requested, although the observed test Brier score changed from 0.04213 raw to 0.04252 calibrated; this slight deterioration is reported.
- The selected XGBoost model uses SHAP TreeExplainer for local attributions. An offline allowlist and edit-distance brand lookalike signal are supplemental heuristics only; the allowlist does not change the predicted probability.
- URL model probabilities describe resemblance to this prepared corpus. They cannot establish that a URL is malicious or safe, or account for current site content, DNS, redirects, TLS, compromised sites, or distribution shift. Inference remains network-free.

## Task 5 — General AI-generated image detector

- The machine has CPU-only PyTorch and no CUDA. Four pretrained feature encoders were compared (ResNet-18, ResNet-18 with radial FFT features, EfficientNet-B0, and the ViT-based DeiT-Tiny encoder); only small MLP heads were trained using AdamW and cosine scheduling, with maximum eight epochs and early stopping. Mixed precision was not used. The host can run CPU inference; warmed calls averaged 155.5 ms including a saliency image.
- The Tiny GenImage local subset has 3,000 images and no subject labels. To keep training and post-processing evaluation within CPU limits, the deterministic split uses 1,200 balanced train images, 300 validation images, 900 seen-generator test images, and a separate 600-image Midjourney/real cross-generator test. Midjourney is absent from training and validation. A dedicated frequency branch was included; no face detector is used.
- Candidate selection uses validation PR-AUC only. Although the selected EfficientNet-B0 has 0.9089 in-distribution F1, its held-generator F1 is 0.5768 (ROC-AUC 0.6076), an F1 gap of -0.3321. The frozen ViT candidate reaches 0.6167 held-generator F1 but has lower validation PR-AUC and therefore is not selected. Strong generalization limits are displayed and documented; no metric is presented as evidence of general performance over every generator or subject.
- The ViT checkpoint is published with a ViT base configuration; its base encoder weights loaded from the DeiT-Tiny source. The unused pooler was newly initialized and is not used for the CLS embedding. Attention rollout is available if that candidate is packaged; selected EfficientNet inference uses Grad-CAM.
- Source-card terms for Tiny GenImage are CC BY-NC-SA 4.0 and restrict downstream use. The dataset has no subject/category labels, so separate subject-level performance is unavailable and stated as such.

## Task 6 — Forensics and universal screenshot pipeline

- The host has `pytesseract` installed but no Tesseract executable. OCR automatically selects RapidOCR (ONNX Runtime CPU) here and will select Tesseract when its executable is available. The saved OCR evaluation therefore reports RapidOCR results.
- The forensic signal module reports ELA, noise-residual variation, and SIFT/ORB feature matches as indicators only. The 60 Task 2 manipulation samples are synthetic, evaluation-only, and paired to source imagery; no trained forensic classifier or accuracy claim is justified from this split.
- The screenshot evaluation uses 24 existing synthetic PIL fixtures, with 8 each clear, Gaussian-blurred, and rotated. Measured mean CER is 0.4918 (clear 0.1250, blurred 1.0269, rotated 0.3235); URL extraction found all 8 included URLs. This sample is small and synthetic and does not represent real screenshot distributions.
- Extracted contact and money entities are masked from returned text. Raw text remains in memory for local predictor calls and is not persisted by the pipeline. Screenshot image-region detection uses a contour/layout heuristic and can miss embedded image regions.

## Task 7 — API and combined risk assessment

- The process warms NLP, URL, and AI-image predictors once at startup. Artifact failures mark the API degraded; a single lazy retry is allowed on first use, then endpoints return structured 503 errors. Forensics remains a direct CPU heuristic.
- The combined fusion experiment used 24 constructed combinations of synthetic screenshot-message labels, URL test-partition labels, and held-out image test labels plus real model predictions. Ground truth is the union of source scam/phishing/AI labels. The set is imbalanced (20 risk-positive, 4 risk-negative), so its comparison is exploratory and not validation of real-world calibration.
- Maximum fusion achieved the highest macro-F1 (0.7949) and accuracy (0.8750), and was selected for the combined score. Weighted average and noisy-OR scores are retained in the CSV. YAML weights are renormalized over present modules for contribution attribution and factor ordering; strong URL and credential signals apply an additional explicit nonlinear boost and floor.
- The measured local URL load check was one API process on loopback: 24 requests, concurrency 4, 58.84 requests/s, mean 66.52 ms and p95 83.91 ms. It is not a multi-worker or remote-network benchmark.
- History is opt-in and requires `save: true`; only result JSON is stored in SQLite. Docker and Compose definitions were added, but the Docker executable is unavailable on the host, so images were not built.

## Task 9 — Integration evaluation and environment limits

- The 64-case live API suite is a balanced constructed scenario evaluation, not an independent dataset. Elevated means the configured Moderate/High/Very High level. It achieved 0.6406 accuracy, 0.6363 macro-F1 and 0.6761 elevated-risk F1 with confusion matrix `[[17,15],[8,24]]`; all 64 requests returned successfully. This score describes this scenario mix only.
- The local Windows environment did not have GNU Make (`make setup` returned command-not-found). Existing ignored prepared data, installed virtualenv dependencies and frontend `node_modules` were already present. Therefore `make setup`, `make data`, and `make train` were not verified from a clean clone; the README documents GNU Make prerequisites and PowerShell equivalents. Trained inference artifacts remain tracked for immediate local serving.
- Performance samples are loopback measurements from one CPU-only API process. CUDA was unavailable. The load run used 20 requests at 10 simultaneous clients and 50 at 50 clients; all succeeded. The limiter is process-local. Results are measurements on this host, not deployment capacity claims.
- The demo launchers install missing runtime dependencies, start the combined local server, wait for health, and open the site. Vite chunk output retains the upstream 656 kB minified bundle advisory; TypeScript and lint checks pass.

## Task 10 — Academic report format and export

- `reference/` contains only `.gitkeep`, so there was no supplied PDF template to reproduce. The report follows the requested chapter order and standard academic front matter, with neutral submission placeholders for the team to complete.
- Microsoft Word and LibreOffice are unavailable on this host. `report/build_report.py` creates the DOCX with native TOC, list-of-figures, list-of-tables, sequence, and page fields, and exports the PDF from the same content blocks via ReportLab. This avoids claiming a Word-rendered PDF; Word fields update when opened.
- Reported numerical values are loaded from tracked `results/` data and mapped in `report/NUMBERS_SOURCE.md`. No SUS responses were available, and the report explicitly leaves that evaluation pending.

## Task 11 — Presentation generation and preview

- The requested topics are grouped into 17 slides so the deck remains inside the 15–18 slide limit. Speaker notes contain a timed script targeting ten minutes.
- Result bars are generated directly from tracked JSON/CSV values rather than copied screenshots of old charts. Captured product screens are used only as illustrative UI images.
- PowerPoint and LibreOffice are unavailable on the host. The committed PNG previews are rendered from each slide's actual shape coordinates, colors, text, and embedded images with a local Pillow rasterizer. They were visually inspected; native Office rendering should still be checked if available on the presentation machine.

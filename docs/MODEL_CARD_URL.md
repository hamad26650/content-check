# URL phishing risk model card

## Intended use

An offline screening component for the Digital Content Authenticity & Scam Detection Platform. It estimates whether an input URL resembles phishing URLs in the training corpus and reports a probability with readable contributing indicators. It is a decision aid for triage, not a malware scanner, browser reputation service, or guarantee of safety. It does not open URLs, resolve DNS, follow redirects, or make inference-time network requests.

## Data and preparation

The module uses the Task 2 prepared URL corpus documented in [`DATASETS.md`](DATASETS.md), derived from the UCI PhiUSIIL phishing URL dataset, the verified-online PhishTank feed, and Tranco top-site candidates. The corpus contains 311,073 prepared rows (166,228 phishing-labelled and 144,845 legitimate candidates). Labels inherit source limitations: Tranco domains can be compromised and the source feeds do not represent all current campaigns. The split is by registered domain; training has 256,149 rows and the held-out test partition has 54,924 rows. No registered domain is shared across those partitions.

Because the host has no CUDA device, training was bounded to a deterministic balanced sample of 60,000 rows from the domain-grouped training partition. A further 20% domain-held-out partition (11,389 rows) was reserved for isotonic calibration. The final fitted estimator uses 48,611 rows. GroupKFold with three folds was used to compare candidates, grouped by registered domain. Seed: 41.

## Features and model

The fixed 25-feature extractor uses URL length and structure, hostname/path shape, character counts and ratios, Shannon entropy, IP-address hosts, IDNA/punycode, Unicode, HTTPS, known shorteners, suspicious lexical terms, a small risky-TLD set, brand terms in subdomains, ports, query parameters, and fragments. Feature extraction uses only the submitted string and Python URL parsing. No live network calls are made.

Logistic Regression, Random Forest, XGBoost, and LightGBM were compared. The selection rule was highest mean three-fold grouped validation PR-AUC. XGBoost 2.1.4 won with mean grouped PR-AUC 0.9845 (standard deviation 0.0063) and mean grouped F1 0.9437 (standard deviation 0.0152). Its binary probabilities are isotonic-calibrated using the separate group-held-out calibration rows. The packaged files are under `ml/url/artifacts/`.

## Held-out evaluation

The calibrated XGBoost result on the full 54,924-row registered-domain-held-out test set is accuracy 0.9464, precision 0.9813, recall 0.9048, F1 0.9415, ROC-AUC 0.9794, and PR-AUC 0.9822. The confusion matrix at probability threshold 0.5 is `[[28306, 452], [2492, 23674]]` (legitimate first, phishing second). Test Brier score is 0.04252 after isotonic calibration and 0.04213 before calibration, so calibration slightly worsened this test-set measure; the calibration curve and values are retained rather than implying improvement. All candidate scores, cross-validation means/standard deviations, and leakage diagnostics are saved in `results/metrics/url_metrics.json`; test comparison is in `results/tables/url_model_comparison.csv`.

The deliberate random-row leakage diagnostic gave F1 0.9477 versus 0.9415 on the domain-held-out test set, a +0.0062 difference. It had 747 registered domains appearing in both random partitions. This is an illustration of the optimistic effect of domain overlap, not a comparable independent test because the random diagnostic uses a different split of the bounded training sample.

## Explainability and heuristics

The predictor returns local SHAP feature contributions translated to plain-English factors where the selected model's explainer supports them. If SHAP initialization or a prediction explanation fails, it includes transparent observed lexical/structural indicators and a warning. An offline exact-domain allowlist is explicitly marked as a weak heuristic and never overrides the model probability. Lookalike warnings compare the second-level hostname label against a short embedded brand list using fuzzy edit similarity; they are not evidence of ownership or intent.

## Limitations and risks

- This is a static lexical/structural classifier. It cannot assess live content, redirects, DNS, TLS certificates, hosting reputation, page behavior, or whether a legitimate site was compromised.
- Dataset labels and collection periods can be noisy or stale. The exact test set is source-mixed and may share collection artifacts with training despite domain separation.
- CPU constraints mean the estimator trained on 60,000 of 256,149 eligible training rows; scores may differ with a larger sample or future data.
- Calibration reflects the observed calibration sample and class balance, not necessarily a deployed traffic distribution.
- Unicode IDNA normalization can render visually similar names as ASCII punycode, but the lookalike list is small and cannot cover all brands, languages, or confusable characters.
- A low estimated probability is not a safety certification. Users should verify sensitive requests through a separate, known-good channel.

## Reproduction

From the repository root, run `.venv/Scripts/python -m ml.url.train`. It regenerates the fitted artifacts, comparison table, JSON metrics, and palette-matched 300 dpi figures. Run `.venv/Scripts/python -m pytest tests/test_url_predictor.py -q` for module checks.

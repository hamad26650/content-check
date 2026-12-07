# Version 1 API

The FastAPI service is local-first. OpenAPI and interactive documentation are available at `/openapi.json`, `/docs`, and `/redoc`. Endpoints accept content in memory; upload spools are closed after reads. Nothing is persisted unless the separate history endpoint receives explicit `save: true`.

Base path: `/api/v1`

| Method | Endpoint | Input | Purpose |
|---|---|---|---|
| GET | `/health` | none | API readiness and model availability |
| GET | `/models` | none | Model versions, saved metrics, and limitations |
| POST | `/analyze/image` | multipart `file` | AI image probability plus manipulation indicators |
| POST | `/analyze/text` | JSON `{"text": "..."}` | Scam probability and category |
| POST | `/analyze/email` | JSON `{"text": "headers and body"}` | Header parsing, text and URL analysis |
| POST | `/analyze/url` | JSON `{"url": "https://..."}` | Offline URL phishing estimate |
| POST | `/analyze/screenshot` | multipart `file` | OCR and routing through local analysis modules |
| POST | `/analyze/combined` | multipart optional `text`, `url`, `image`, `screenshot` | Combined available-module assessment |
| POST | `/report/pdf` | JSON `{"result": <analysis response>}` | Download a palette-matched PDF |
| POST | `/history` | JSON `{"save": true, "result": {...}}` | Explicitly save result JSON in local SQLite |
| DELETE | `/history/{record_id}` | none | Delete a saved record |

Image uploads are sniffed from their bytes and checked against a declared image MIME type. The image cap is 15 MiB and the decoded dimension cap is 40 million pixels. Text input is limited to 20,000 characters; URL input to 8,000. A process-local rate limiter permits 120 requests per client per 60 seconds by default. Configure `AUTHENTICITY_CORS_ORIGINS` as a comma-separated list for the local frontend. Use a shared gateway limiter in a multi-worker deployment.

Every response includes `X-Request-ID`. Errors use this shape, without echoing submitted content:

```json
{
  "error": {
    "code": "MIME_MISMATCH",
    "message": "Declared media type does not match the detected image content.",
    "request_id": "00000000-0000-0000-0000-000000000041"
  }
}
```

## Example text request and response

Request:

```json
{"text":"Your account will be suspended. Send your OTP to verify."}
```

The following values are copied from one real local inference run and risk-engine assembly on this synthetic sample. The complete response, including model explanations, is saved in `results/metrics/api_sample_text_response.json`.

```json
{
  "analysis": {
    "text": {
      "scam_probability": 0.9915966386554622,
      "label": "scam",
      "category": "other",
      "signals": [{"type":"credential_request","span":"OTP","start":42,"end":45,"reason":"Requests or mentions a password, OTP, PIN, or security code."}]
    }
  },
  "risk_assessment": {
    "overall_score": 99.71,
    "weighted_average_score": 99.16,
    "level": "Very High",
    "fusion_method": "maximum",
    "wording": "The available checks show characteristics associated with digital-content risk; this is a probabilistic assessment.",
    "contributing_factors": [{"module":"scam","probability":0.9915966386554622,"weight":1.0,"weighted_points":99.15966386554622}],
    "modules": {"scam":{"available":true,"probability":0.9915966386554622,"weight":1.0}},
    "uncertainty_notes": ["URL risk was not assessed for this input."],
    "recommendations": ["Do not share an OTP, password, or PIN in response to this content.","Verify the sender through an official channel you locate independently."]
  }
}
```

Combined multipart requests include any non-empty selection of text, URL, image, and screenshot. The measured scenario comparison selected maximum fusion by macro-F1. The overall score uses the highest available module probability, with minimums and a nonlinear boost for strong phishing or credential signals. Configured YAML weights are renormalized over available modules for contribution attribution and factor ordering. The small scenario experiment and its limits are in `results/tables/risk_fusion_comparison.csv`, `results/tables/risk_fusion_scenarios.csv`, and `results/metrics/risk_fusion_metrics.json`.

### RQ7: fusion rule comparison

Twenty-four constructed scenarios combined measured NLP and URL predictions with images from the prepared held-out image split. Ground truth is positive when at least one source label is scam, phishing, or AI-generated. This exploratory sample is imbalanced (20 positive, 4 negative) and is not an independent deployment validation set.

| Fusion rule | Accuracy | Macro-F1 | Recall | ROC-AUC | PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Weighted average | 0.4583 | 0.4338 | 0.4000 | 0.8000 | 0.9510 | 0.2796 |
| Noisy-OR | 0.7917 | 0.7052 | 0.8000 | 0.8625 | 0.9708 | 0.1524 |
| Maximum (selected) | 0.8750 | 0.7949 | 0.9000 | 0.8750 | 0.9710 | 0.1042 |

The selected maximum method had 1 false positive and 2 false negatives at a 0.5 threshold on those 24 scenarios. This small constructed experiment favors maximum fusion; it does not establish population-level calibration. YAML weights still normalize module contributions and their ordering in the explanation. The nonlinear alert boost and floors are additional rules beyond the compared raw fusion scores.

The saved local load test sent 24 URL requests at concurrency 4; all returned HTTP 200. Observed loopback throughput was 58.84 requests/s, mean latency 66.52 ms, and p95 83.91 ms. See `results/metrics/performance.json`; this is one single-process local run.

Saved measurements include the existing module holdout metrics at `results/metrics/nlp_metrics.json`, `url_metrics.json`, and `image_metrics.json`, the constructed fusion evaluation, and a local API load measurement at `results/metrics/performance.json`.

Run locally with `.venv/Scripts/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`. The supplied `docker-compose.yml` builds the API and Vite frontend with `docker compose up --build`; Docker was not installed on the development host, so container builds could not be exercised here.

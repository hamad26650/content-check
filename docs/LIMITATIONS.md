# Limitations and responsible use

This prototype assigns probabilistic risk scores to submitted content. A high score does not prove fraud or synthetic origin; a low score does not prove safety. Verify important claims using a trusted channel.

## Coverage

- Message and email detection depends on labeled training examples and may miss novel or culturally specific tactics.
- URL signals are derived from URL structure and available lexical features. The service does not visit the destination, check current reputation, or establish ownership.
- Image AI detection can fail on unseen generators, recompression, editing, crops, screenshots, and natural image variation. Heatmaps indicate model sensitivity, not proof of manipulation.
- Screenshot OCR can omit, reorder, or misread small, stylized, low-contrast, blurry, or non-English text. Extracted URLs may be incomplete.
- Combined risk depends on which modules are available; missing signals lower coverage. Overall score is a heuristic fusion, not a calibrated universal probability.
- Constructed scenarios and held-out benchmark splits do not establish real-world accuracy, fairness, or security against adaptive attackers.

## Privacy, ethics, and use

Uploads are processed locally in memory and history is opt-in. Avoid submitting sensitive personal or financial information. Users should verify with official channels, provide a way to contest outcomes, and never use scores as the sole basis for consequential decisions. This is AI-assisted risk assessment, not a legal or forensic certification.

## Compute and dependencies

The reference environment uses CPU inference. OCR quality depends on bundled/runtime OCR support. Dataset acquisition depends on external source availability and license terms. See `DECISIONS.md` and model cards for experiment-specific constraints.

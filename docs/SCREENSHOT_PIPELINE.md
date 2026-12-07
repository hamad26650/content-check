# Screenshot and pasted-email pipeline

`ml/screenshot_pipeline.py` provides an in-memory route for screenshots and pasted email. Screenshots are EXIF-oriented and OCRed by Tesseract when its executable and `pytesseract` are available. Otherwise, the pinned RapidOCR ONNX CPU engine is used. The current host has no Tesseract executable, so actual evaluation used RapidOCR.

The pipeline extracts plain and common obfuscated URL forms, masks email addresses, phone numbers, and money amounts in returned text, routes recognized text and URLs to the existing local NLP and URL predictors, finds large rectangular regions for optional image scoring, and optionally runs whole-image forensic indicators. Raw OCR text is kept only in memory and used internally for scoring. It is not written to a result file.

Pasted email headers are parsed as user-supplied strings; sender identity is not verified. Screenshot image-region detection is a contour/layout heuristic and may miss embedded images or mistake large layout blocks for them. All prediction outputs remain probabilistic.

`results/tables/screenshot_pipeline_eval.csv` and `results/metrics/screenshot_pipeline_metrics.json` report one measured run on 24 Task 2 synthetic fixtures, including clear, Gaussian-blurred, and slightly rotated variants. The fixture set contains no personal data and is not representative of all devices or real-world screenshot quality. Results and URL extraction metrics should be read as synthetic pipeline checks only.

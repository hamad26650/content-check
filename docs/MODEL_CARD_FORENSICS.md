# Image manipulation indicators

## Intended use

The module in `ml/forensics/predictor.py` provides secondary visual indicators for user review. Its score is indicative, not conclusive, and is not a forensic certification or a claim that editing occurred.

## Methods

It computes JPEG Error Level Analysis (ELA), block-level high-frequency noise residual variation, and repeated local keypoints using SIFT when the installed OpenCV build provides it, with ORB as the fallback. ELA differences and matched locations are drawn in the project red-orange palette. The inference path operates on in-memory bytes and does not write uploads to disk.

## Data and evaluation limits

Task 2 prepared 60 spliced or copy-move images with masks in `results/tables/manipulation_manifest.csv`. This is a small, synthetic, evaluation-only set made from prepared real images. It is not an independent natural manipulation benchmark, and its paired-source structure does not support a defensible classifier train/test split. No learned ELA/noise classifier is reported. Consequently, no classifier accuracy, F1, or AUC is claimed.

No trusted original is provided to the predictor. Screenshots, resizing, recompression, natural repeated textures, and editing software can all change these indicators. ELA is calculated after JPEG recompression and may be weak or misleading for non-JPEG inputs.

## Output

`analyze(image_bytes)` returns a 0–1 heuristic `manipulation_score`, component indicators, approximate bounding boxes for keypoint matches, a red-orange heatmap PNG encoded as base64, caveats, and observed local latency. Region boxes point to matching keypoints, not verified edited areas.

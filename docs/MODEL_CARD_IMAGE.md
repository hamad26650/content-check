# General image AI-likelihood model card

## Intended use

This model is an offline triage aid for estimating whether a submitted image resembles the AI-generated examples in the prepared benchmark. It accepts any visual subject and uses no face detector or face-specific branch. It is not a forensic certification, proof of authorship, or guarantee that an image is real or generated. A low AI probability must not be presented as an authenticity certificate.

## Data and split design

The source is the Task 2 Tiny GenImage subset (3,000 balanced images from `TheKernel01/Tiny-GenImage`, dataset-card licence CC BY-NC-SA 4.0). The curated manifest records 1,500 AI and 1,500 real images. AI generator labels are ADM, BigGAN, GLIDE, and Midjourney. ADM, BigGAN, and GLIDE are the only AI generator sources used for training. Midjourney is held out completely for the cross-generator test. The source manifest has no subject labels; therefore no per-subject score can be claimed, and subject-category results are explicitly marked unavailable.

The original source training partition was deterministically divided by generator into 200 train, 50 validation, and 150 in-distribution test images per seen generator. Real training-partition images were divided into 600 train, 150 validation, and 450 in-distribution test examples. Final counts are 1,200 train images (balanced), 300 validation images (balanced), and 900 in-distribution test images (balanced). The cross-generator test is the untouched 300 Midjourney images plus the 300 real images in the Task 2 source test partition. File paths are disjoint across train, validation, in-distribution, and cross-generator partitions.

The host had no CUDA device and ran on CPU. All visual encoders were frozen pretrained feature extractors; only a small MLP head was optimized with AdamW (learning rate 0.002, weight decay 0.001), cosine learning-rate schedule, fixed seed 41, and validation-loss early stopping (patience two, maximum eight epochs). The selected head stopped after three epochs. Batch size was 24. A second augmented view of each training image used random crop/flip and a sampled JPEG, blur, resize, or noise transform. The frequency candidate adds 16 radial FFT power features to ResNet-18 embeddings.

## Candidate comparison and selection

Candidates were selected by validation PR-AUC only; neither test partition was used for selection. The table gives measured validation PR-AUC, in-distribution test F1, and held-generator test F1:

| Candidate | Validation PR-AUC | In-distribution F1 | Midjourney held-out F1 |
|---|---:|---:|---:|
| ResNet-18 | 0.9728 | 0.9060 | 0.5437 |
| ResNet-18 + FFT features | 0.9712 | 0.9089 | 0.5580 |
| EfficientNet-B0 (selected) | 0.9728 | 0.9089 | 0.5768 |
| Frozen DeiT-Tiny/ViT encoder | 0.9725 | 0.8981 | 0.6167 |

The frozen ViT candidate uses the pretrained encoder from `facebook/deit-tiny-patch16-224`; Hugging Face exposes its base as ViT. Only its unused pooler layer was newly initialized. The final packaged model is EfficientNet-B0 because it had the highest validation PR-AUC (0.9728399), not because of its held-out score.

## Held-out metrics

EfficientNet-B0 in-distribution test metrics (900 images; 450 real / 450 AI): accuracy 0.9122, precision 0.9448, recall 0.8756, F1 0.9089, ROC-AUC 0.9693, PR-AUC 0.9731, ECE 0.0159. The confusion matrix in `[real, AI]` order is `[[427, 23], [56, 394]]`.

Held-generator cross-generator test metrics (600 images; 300 real / 300 Midjourney AI): accuracy 0.5867, precision 0.5909, recall 0.5633, F1 0.5768, ROC-AUC 0.6076, PR-AUC 0.6242, ECE 0.2369. The confusion matrix in `[real, AI]` order is `[[183, 117], [131, 169]]`. The F1 generalization gap is -0.3321. This large degradation shows that the detector frequently misses the unseen generator and that the high in-distribution score does not transfer reliably.

Temperature scaling was fitted on the 300-row validation set. Validation ECE is 0.0393. The two assessment thresholds were selected on validation using a 0.90 precision target while preserving an uncertainty band: `Likely real` for AI probability at or below 0.3575, `Likely AI-generated` at or above 0.4575, and `Uncertain` between them. These thresholds are not guarantees of the stated precision under a changed distribution.

## Robustness and explanation

The selected model was evaluated on both complete test partitions after JPEG quality 95/75/50, resize to 50%/25%, Gaussian blur, and screenshot-like resize/recompression. On the unseen-generator subset, F1 was 0.5748 at JPEG 95, 0.5778 at JPEG 75, 0.5552 at JPEG 50, 0.5317 at 50% resize, 0.4807 at 25% resize, 0.5143 with blur, and 0.5329 after screenshot-like recompression. The in-distribution results and all measures are in `results/tables/image_robustness.csv` and `results/metrics/image_metrics.json`.

For CNN candidates, the inference API returns a Grad-CAM overlay for the AI logit; if ViT is selected, it uses last-layer class-attention rollout. Heatmaps are qualitative saliency views, not causal explanations. Eight saved overlays and an FFT magnitude illustration are in `results/figures/`.

## Inference and privacy

The packaged inference class is [`ml/image/predictor.py`](../ml/image/predictor.py). It validates allowed image formats, enforces a 15 MiB byte limit and a pixel limit, applies EXIF orientation, composites transparency onto white, converts to RGB, and analyzes only the first frame of animated GIFs. Inputs are held in memory and are not written to disk or sent over the network. The measured warmed CPU mean latency was 155.5 ms over 30 calls (p95 198.9 ms), including saliency generation.

The predictor reports calibrated `ai_probability` and `real_probability`, a validation-threshold assessment, confidence level, PNG heatmap, resolution/compression flags, and warnings. Low-resolution or heavily JPEG-compressed inputs raise an explicit warning that unseen generators may be missed. That caution is also included for every valid prediction.

## Failure modes and limitations

- Cross-generator performance is near chance on this small Midjourney holdout; unseen-generation methods may be missed. The 300 held-out AI images do not represent all generators or future models.
- The dataset is small, source-specific, and not annotated by subject. No claim of balanced performance across people, animals, objects, products, artwork, or scenes can be made separately, though the model is general-image and never detects faces.
- Source images are already resized/compressed JPEGs. Post-processing robustness transforms cannot reproduce the full range of social-platform processing or editing workflows.
- Saliency highlights model-sensitive image regions and can be unstable; it does not locate every synthetic artifact.
- Class probabilities and confidence may be miscalibrated after generator, subject, language/culture, resolution, or compression distribution shift.
- The source licence is non-commercial/share-alike; downstream use must respect the dataset card terms.

## Reproduction

From the repository root, run `.venv/Scripts/python -m ml.image.train`. It recreates the selected checkpoint, measured metrics, training history, tables, and figures. Run `.venv/Scripts/python -m pytest tests/test_image_predictor.py -q` for image-specific validation and inference checks.

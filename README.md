# Mandarin mispronunciation detection

A binary audio classifier that flags mispronounced Mandarin vocabulary words. It was built in early 2024 for a
language-learning pronunciation-feedback product.

## Data (`DataSet/`)
| | Clips | Notes |
|---|---|---|
| Correct pronunciations | 9,977 | 100 word folders (`<n>.<word>/NNN.m4a`), about 100 clips per word |
| Mispronunciations | 1,161 | `fold14/`. No word labels; recorded in 21 sessions on 17–18 Feb 2024 |
| **Total** | **11,138** | 1 : 8.6 class imbalance; 13 exact duplicate files |

`annotation.py` writes `file_info_miss_1.csv` (`fold14` → class 0 = incorrect, everything else → 1).

## Notebooks
| Notebook | What it does |
|---|---|
| `Mispronunciation_Detection.ipynb` | **Original 2024 model.**<br>• 50 librosa MFCCs averaged over time<br>• Keras Dense 256 → 512 → 1 (dropout 0.5)<br>• balanced class weights, Adam, 15 epochs<br>• one random 80/20 split<br>Trained on a Colab T4 GPU; the committed outputs are from a later local run. Kept as the historical record. |
| `mfcc_dense_evaluation.ipynb` | Re-evaluates the same model honestly:<br>• grouped 5-fold cross-validation<br>• de-duplicated clips<br>• a shortcut check on file metadata |
| `yamnet_transfer_learning.ipynb` | Transfer learning:<br>• frozen [YAMNet](https://tfhub.dev/google/yamnet/1) (AudioSet) embeddings, mean ‖ max pooled<br>• dense head trained on top<br>• same folds and metrics as above |

`mispron_utils.py` holds the shared code: manifest, grouping, audio decoding and metrics.

## Results
Metrics are for the **mispronounced** class. The grouped rows are means ± std over 5 folds.

| Model | Evaluation | Accuracy | Precision | Recall | **F1** | PR-AUC |
|---|---|---|---|---|---|---|
| MFCC + dense | random 80/20 split (original protocol) | 97.8% | 0.83 | 0.99 | 0.90 | 0.98 |
| MFCC + dense | **grouped 5-fold** | 95.3% | 0.77 | 0.83 | **0.78 ± 0.08** | 0.85 |
| YAMNet + dense head | random 80/20 split | 95.0% | 0.72 | 0.84 | 0.77 | 0.80 |
| YAMNet + dense head | **grouped 5-fold** | 92.8% | 0.64 | 0.70 | **0.67 ± 0.09** | 0.68 |
| File metadata only (shortcut check) | grouped 5-fold | 91.0% | 0.58 | 0.69 | 0.62 | 0.57 |

For reference, the majority-class baseline accuracy is 89.6%.

**Reading the results**
- **The random split overstates performance.**
  - The original notebook reports 98.8% accuracy and F1 0.94 on one random split; a February 2024 Colab run of the
    same notebook gave 98.4% / 0.92.
  - Clips from the same recording session (or the same clip number) end up in both train and test.
  - Grouped cross-validation keeps each group on one side. It gives F1 **0.78** for MFCC + dense, the number to quote.
- **The MFCC baseline beats YAMNet transfer learning on this data.**
  - YAMNet's AudioSet pre-training targets sound events, not phonetic detail.
  - These 1–2 s clips give it only 2–4 frames.
- **Recording-channel confound.**
  - The mispronounced clips were recorded separately: all 48 kHz mono, at about 57 kbps vs about 71 kbps for
    correct clips.
  - A classifier on file metadata alone already reaches ROC-AUC 0.89, so part of any model's score may come from how
    a clip was recorded.
  - A clean benchmark needs correct and mispronounced clips of the same words, from the same speakers and devices.

## Grouped split
`StratifiedGroupKFold` (5 folds, seed 42) on de-duplicated clips:
- Correct clips are grouped by clip number `NNN`, assumed to be the same speaker or session across word folders.
- Mispronounced clips are grouped by recording session (date + hour from `AUDIO-YYYY-MM-DD-HH-…`, or blocks of ten
  `New Recording NNNN` files).

## Run it
```bash
python -m venv .venv && .venv/Scripts/activate      # Python 3.10–3.12; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace mfcc_dense_evaluation.ipynb
jupyter nbconvert --to notebook --execute --inplace yamnet_transfer_learning.ipynb
```
- Audio is decoded with PyAV (bundled ffmpeg), so no system ffmpeg is needed.
- Features are cached in `cache/`.
- Set `MISPRON_DATA_DIR` if `DataSet/` is elsewhere.
- On CPU, a first run takes about 20 minutes per notebook (mostly decoding and feature extraction).
- The MFCC results are deterministic. The YAMNet head can vary in the second decimal between CPU runs.

## Project history
- **The 2024 model is the MFCC + Keras dense network** in `Mispronunciation_Detection.ipynb`, trained on a Colab T4
  GPU. It is the only model built during the original project.
- **YAMNet was not part of the 2024 work.** `yamnet_transfer_learning.ipynb` was added in December 2026 as a
  comparison, and it does not beat the MFCC baseline.
- **No on-device export:** this repo contains no TFLite or mobile export.
- **Headline result: F1 0.78 on mispronounced clips (session-grouped cross-validation).** The 0.94 F1 from the
  original random split is inflated by session overlap and should not be quoted.

## Changelog
- **2024-03:** original MFCC + dense notebook and dataset.
- **2026-12:**
  - Fixed the notebook name typo (`Datection` → `Detection`).
  - Added the grouped re-evaluation, the YAMNet transfer-learning notebook, shared utilities, a clean
    `requirements.txt` and this README.
  - `annotation.py` now honours its folder argument.
  - The original notebook's cell labelled "Training Accuracy" actually evaluates the **test** split; it's left
    unchanged as the historical record.

# Bangla Handwritten Character Recognition Using CNN

Deep Learning lab assignment. A PyTorch re-implementation of:

> M. T. Sabira et al., *Bengali Handwritten Character Recognition Enhanced with Morphological Preprocessing and Attention Mechanism-based Convolutional Neural Network*, ICCA 2024. https://doi.org/10.1145/3723178.3723246

## Files

| File | Description |
|---|---|
| `Bangla_Handwritten_Character_Recognition.ipynb` | Google Colab notebook (data, preprocessing, model, training, evaluation) |
| `Bangla_Handwritten_Character_Recognition_Report.docx` | One-page report |

## What is implemented

- **Dataset:** BanglaLekha-Isolated (84 classes), downloaded from [Mendeley Data](https://data.mendeley.com/datasets/hf6sf8zrkc/2). A stratified 50% subset is used, split 72% / 18% / 10% (train / val / test).
- **Preprocessing (from the paper):** morphological opening on one class and closing on the other for 8 pairs of similar characters (5×5 kernel, 1 iteration), resize to 80×80, min-max normalization, augmentation (zoom 0.2, shift 0.1).
- **Model (Fig. 2 of the paper):** CNN with residual blocks, Efficient Channel Attention (ECA), upsampling and feature concatenation, global average pooling and dense layers.
- **Training:** Adam (lr 1e-4), batch size 32, L1 on the dense layer, 30 epochs.
- **Improvement tried:** learning rate 1e-3 with cosine annealing. The better model is chosen by validation accuracy.

## Results (test set, 8,306 images)

| Model | Val. acc. | Test acc. | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Baseline (lr 1e-4) | 94.59% | 93.64% | 93.76% | 93.64% | 93.61% |
| **Improved (lr 1e-3 + cosine)** | **94.90%** | **94.20%** | **94.28%** | **94.19%** | **94.17%** |
| Paper (full data, 50 epochs) | – | 96.29% | 96.89% | 96.08% | – |

## How to run

Open the notebook in Google Colab, select a **T4 GPU** runtime, and run all cells. The dataset is downloaded automatically (about 197 MB).

<a href="https://colab.research.google.com/github/Hazerakteritu/bangla-handwritten-character-recognition/blob/main/Bangla_Handwritten_Character_Recognition.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

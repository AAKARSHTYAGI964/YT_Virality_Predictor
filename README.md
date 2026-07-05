# ViralVision: Multimodal YouTube Virality Prediction

A machine learning pipeline that predicts YouTube video virality scores by leveraging multimodal information extracted from video metadata, titles, and thumbnails.

## Overview

This project was developed for the **Viral Vision: YouTube Virality Predictor Challenge** on Kaggle. The objective is to estimate the virality score of a YouTube video using information from multiple data sources, including:

* Video metadata (subscriber count, video duration, publish time)
* Multilingual video titles containing emojis and hashtags
* Thumbnail images

---

## Feature Engineering

### Tabular Features

* **Log-transformed numerical features:** Subscriber count, video duration, and days since publication are highly skewed; logarithmic scaling improves feature distribution and model learning.
* **Temporal encoding:** Publication hour, weekday, and month are represented using cyclical sine/cosine transformations to preserve periodic relationships.
* **Target encoding:** Quantile-binned versions of subscriber count, duration, and publication age are encoded using fold-wise statistics such as mean, standard deviation, minimum, maximum, and sample count.

### Title Features

* **Lexical indicators:** Extracted counts of emojis, hashtags, exclamation marks, question marks, and fully capitalized words.
* **Sentiment analysis:** Computed VADER compound sentiment scores.
* **Text embeddings:**

  * **E5** (`intfloat/multilingual-e5-large`) for multilingual semantic representations.
  * **Qwen** (`Qwen/Qwen3-Embedding-0.6B`) for instruction-tuned embeddings optimized through task-specific prompting.

### Thumbnail Features

* **Deep visual embeddings:**

  * **CLIP** (`laion/CLIP-ViT-g-14-laion2B-s12B-b42K`) for general-purpose visual feature extraction.
  * **SigLIP** (`google/siglip-so400m-patch14-384`) to provide complementary image representations.
* **Low-level visual features:** Brightness, saturation, and edge density extracted using HSV color space and Canny edge detection.
* **Missing image handling:** Missing thumbnails are replaced using zero-image imputation with an additional binary indicator feature.

### Dimensionality Reduction

High-dimensional embedding vectors are reduced to **50 principal components using PCA**, providing an effective balance between information retention and noise reduction.

---

## Model Architecture

### Base Models (5-Fold Cross Validation)

| Model              | Description                                                    |
| ------------------ | -------------------------------------------------------------- |
| LightGBM           | Gradient boosting with early stopping                          |
| LightGBM (DART)    | Dropout-based gradient boosting                                |
| XGBoost            | Histogram-based gradient boosting                              |
| CatBoost           | Gradient boosting optimized for categorical features           |
| Random Forest      | Ensemble of bagged decision trees                              |
| RealMLP            | Deep neural network for tabular data                           |
| LightAutoML (LAMA) | AutoML framework combining linear models and gradient boosting |

### Ensemble Strategy

* Generated out-of-fold predictions from all seven base models.
* Combined predictions using **Ridge Regression** as the meta-learner for final stacking.

---

## Key Findings

### Title Analysis

* Videos containing more emojis and hashtags generally exhibited lower variance in virality while maintaining a higher median score.
* Weekend uploads demonstrated slightly better median virality and more consistent performance than weekday uploads.
* Frequent high-performing phrases identified through n-gram analysis included:

  * *try not to laugh*
  * *viral shorts*
  * *DIY craft*

---

## Project Structure

```text
├── main.ipynb          # Complete training and inference pipeline
├── train.csv           # Training dataset
├── test.csv            # Test dataset
├── embeddings/         # Precomputed text and image embeddings
│   ├── clip_train.npy
│   ├── clip_test.npy
│   ├── siglip_train.npy
│   ├── siglip_test.npy
│   ├── qwen_train.npy
│   ├── qwen_test.npy
│   ├── train_emb.npy   # E5 embeddings
│   └── test_emb.npy
└── thumbnail/          # Downloaded thumbnail images
    ├── train/
    └── test/
```

---

## Requirements

```text
torch
transformers
sentence-transformers
lightgbm
xgboost
catboost
scikit-learn
pytabkit
lightautoml
vaderSentiment
opencv-python
pandas
numpy
emoji
```

---

## Usage

1. Place `train.csv` and `test.csv` in the project directory.
2. Execute the notebook (`main.ipynb`) sequentially:

   * Install the required dependencies.
   * Generate text and image embeddings (or load the precomputed embeddings).
   * Train all base models using 5-fold cross-validation.
   * Stack the model predictions using Ridge Regression.
   * Generate the final submission file.

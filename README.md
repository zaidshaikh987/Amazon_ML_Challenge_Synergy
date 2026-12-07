
# Amazon ML Challenge 2025 — Smart Product Pricing

A multimodal machine learning project for predicting product prices using product-catalog text and product images. The project explores text representation, pretrained visual embeddings, feature fusion, gradient-boosting regressors, and SMAPE-based evaluation.

> **Results transparency:** The best measured validation result documented in the experiment notes is approximately **45% SMAPE**, using TF-IDF text features, EfficientNetV2B0 image embeddings, and an ensemble of XGBoost, LightGBM, and CatBoost. Other model combinations and architectures described below are experiments or optimization directions; they should not be interpreted as part of the measured best run unless the corresponding training artifacts and logs are available.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [System Architecture](#system-architecture)
- [Dataset and Exploratory Data Analysis](#dataset-and-exploratory-data-analysis)
- [Preprocessing](#preprocessing)
- [Feature Extraction](#feature-extraction)
- [Model Experiments and Results](#model-experiments-and-results)
- [Evaluation Metric](#evaluation-metric)
- [End-to-End Workflow](#end-to-end-workflow)
- [Repository Structure](#repository-structure)
- [Technology Stack](#technology-stack)
- [Limitations and Reproducibility](#limitations-and-reproducibility)
- [Future Improvements](#future-improvements)
- [References](#references)

## Problem Statement

Given a product's catalog information—such as item name, description, brand, bullet points, and quantity/value details—along with its corresponding image, predict the product's selling price.

This is a **multimodal regression** problem because the model learns from two different data modalities:

- **Text:** Product name, description, brand, bullet points, and extracted specifications.
- **Image:** Visual appearance, packaging, product type, and other visual cues.

The competition metric used in the project was **Symmetric Mean Absolute Percentage Error (SMAPE)**.

## System Architecture

The following diagram illustrates the main experimental pipeline associated with the reported best validation result. Text and image features are extracted independently, combined into a multimodal feature matrix, and passed to a gradient-boosting ensemble.

![Amazon ML Challenge 2025 Architecture](amazon_ml_assets/amazon_ml_architecture.png)

### Pipeline Stages

1. **Catalog and Image Input:** Read product metadata and image links from the dataset.
2. **Data Preparation:** Clean text fields, parse quantity information, download images, and handle unavailable or corrupted image files.
3. **Text Representation:** Convert catalog text into TF-IDF features; SVD was also explored to reduce dimensionality.
4. **Visual Representation:** Extract feature vectors from pretrained image models. EfficientNetV2B0 gave the best reported result among the image encoders tested.
5. **Feature Fusion:** Combine the text and image representations into a single feature matrix.
6. **Regression:** Train and compare gradient-boosting models, including XGBoost, LightGBM, and CatBoost.
7. **Evaluation and Prediction:** Evaluate validation predictions with SMAPE and generate price predictions.

## Dataset and Exploratory Data Analysis

The dataset contains product metadata, image links, and target prices.

The project notes describe a dataset with approximately **75,000 training rows and 75,000 test rows**. After the cleaning steps described in the experiments, the final cleaned training dataset contained **56,102 samples**.

These figures refer to different processing stages in the project notes; confirm the exact competition files and row counts when reproducing the experiments.

### Image Analysis

The image EDA included:

- Examining minimum, maximum, and average image dimensions.
- Checking image availability and matching image records to catalog samples.
- Identifying duplicate image files across product records.
- Detecting one missing and one corrupted image in the training set.
- Using zero-valued dummy embeddings for missing or corrupted images during embedding generation.

Duplicate image files do not necessarily mean duplicate product records: multiple catalog entries can point to the same image.

### Text and Structured-Data Analysis

The catalog fields considered included:

- Item name
- Product description
- Brand name
- Bullet points
- Numeric value or quantity
- Unit, such as ounce or fluid ounce

The EDA also examined the distribution of numeric values and prices, missing fields, and the predictive usefulness of catalog attributes. The experiment notes identified `item_name` as an especially useful signal, with structured attributes such as value and unit also providing useful information.

## Preprocessing

### Text Preprocessing

The text-processing experiments included:

- Cleaning punctuation and unnecessary symbols.
- Extracting useful catalog fields.
- Handling missing values in important fields.
- Parsing numeric quantities and their associated units.
- Creating a combined text representation from product metadata.
- Applying TF-IDF vectorization.
- Experimenting with truncated Singular Value Decomposition (SVD) to reduce the TF-IDF feature space.

**Reproducibility note:** Dropping rows with missing values can reduce the available training data. In a production pipeline, consider explicit missing-value indicators or fallback text rather than automatically discarding every incomplete record.

### Image Preprocessing

The image pipeline included:

- Reading image links from the catalog.
- Downloading images and associating them with product records.
- Checking image dimensions and decoding validity.
- Handling missing and corrupted images.
- Generating fallback zero embeddings when an image could not be used.
- Extracting and caching pretrained image features.

### Outlier Handling

The experiments explored the Interquartile Range (IQR) method for identifying extreme values in numeric fields such as price and quantity/value.

Outlier removal should be performed using the training data only and validated carefully: unusually expensive products can be legitimate examples, not necessarily data errors.

## Feature Extraction

### 1. Text Features

Several text representations were explored:

| Representation | Purpose |
|---|---|
| TF-IDF | Sparse lexical representation of product catalog text |
| TF-IDF + SVD | Lower-dimensional dense representation of TF-IDF features |
| BERT Embeddings | Context-aware representation of product text |
| BERT with PEFT/LoRA | Parameter-efficient adaptation explored for product-catalog text |
| Sentence Transformers / MiniLM | Lightweight semantic embeddings described in the optimized-pipeline notes |

The reported best experiment used **TF-IDF-based text features**. The MiniLM pipeline is documented as an additional embedding approach, not as the source of the approximately 45% measured result.

### 2. Image Features

Pretrained visual models were evaluated for extracting image embeddings:

- EfficientNetV2-S
- EfficientNetB7
- ResNet50
- EfficientNetV2B0
- CLIP / BLIP experiments

The feature vectors were extracted from pretrained model representations and stored for reuse during downstream training.

**Best reported image encoder: EfficientNetV2B0.**

The separate optimized-pipeline notes also describe `openai/clip-vit-base-patch32` as a 512-dimensional image encoder. CLIP is an additional representation option; do not assume it was used in the reported best EfficientNetV2B0 experiment.

### 3. Structured Features

The project also considered structured catalog attributes, particularly:

- Numeric product quantity/value.
- Unit information.
- Brand and product-category indicators.
- Item/pack quantity patterns.

Regex-based quantity parsing and engineered indicators (including IPQ, brand, and category features) are described in the project notes. Their exact contribution to the best validation score was not separately recorded.

### 4. Feature Fusion

For the reported experimental approach, text and image features were combined into a multimodal representation before regression.

The optimized-pipeline notes describe one possible embedding configuration:

- MiniLM text embedding: 384 dimensions.
- CLIP image embedding: 512 dimensions.
- Concatenated representation: 896 dimensions.

This 896-dimensional configuration belongs to the MiniLM + CLIP pipeline and should not be confused with the TF-IDF + EfficientNetV2B0 experiment, whose final dimensionality depends on the TF-IDF vocabulary, any SVD settings, and the selected image encoder output.

## Model Experiments and Results

The project compared multiple feature/model combinations.

| Experiment | Text Features | Image Features | Model | Recorded Outcome |
|---|---|---|---|---|
| 1 | TF-IDF | None | Linear Regression, XGBoost | Text-only baseline |
| 2 | TF-IDF | EfficientNetV2-S | XGBoost | Moderate improvement noted |
| 3 | BERT embeddings | None | Neural regression head | Contextual-text experiment |
| 4 | TF-IDF | EfficientNetV2B0 | XGBoost + LightGBM + CatBoost ensemble | **Best reported validation result: approximately 45% SMAPE** |
| 5 | MiniLM embeddings | CLIP embeddings | LightGBM | Separate optimized-pipeline approach; no verified score available in the experiment summary |
| 6 | Fine-tuned BERT / LoRA | Various image encoders | Neural regression experiments | Explored; no verified best score recorded |

### Best Reported Experiment

The best documented validation combination was:

- **Text:** TF-IDF features.
- **Image:** EfficientNetV2B0 pretrained embeddings.
- **Regressors:** XGBoost, LightGBM, and CatBoost.
- **Validation metric:** Approximately 45% SMAPE.

The available notes do not preserve the final model artifacts, exact ensemble weights, complete hyperparameters, or full validation logs. Therefore, the result is reported as an approximate experiment summary rather than a fully reproducible benchmark.

### Additional Optimized-Pipeline Direction

A separate pipeline description documents the following configuration:

| Component | Configuration |
|---|---|
| Text encoder | `sentence-transformers/all-MiniLM-L12-v2` |
| Text embedding size | 384 |
| Image encoder | `openai/clip-vit-base-patch32` |
| Image embedding size | 512 |
| Combined embedding size | 896 |
| Regressor | LightGBM |
| Target transformation | `log1p(price)` |
| Validation | Cross-validation with SMAPE evaluation |

The **<20% SMAPE** value in that pipeline description is a target, not a verified achieved result. The associated training-time and inference-time estimates are also not treated as measured benchmarks here.

### Advanced Architecture Explored as a Design Direction

The project notes also outline a more advanced hybrid architecture involving:

- A Qwen-family text encoder.
- A Marqo e-commerce image encoder.
- Learnable embeddings for categorical units and numerical projections for scalar quantities.
- A gated fusion layer.
- A residual MLP regression head.
- A possible ensemble with LightGBM, XGBoost, and CatBoost.

This is an architectural direction documented in the notes. The available experiment summary does not establish that this entire architecture was trained successfully or produced the reported best score. It is therefore kept separate from the measured experimental pipeline.

## Evaluation Metric

### Symmetric Mean Absolute Percentage Error (SMAPE)

SMAPE measures the relative difference between actual and predicted values, using the average magnitude of the two values as the denominator.

\[
\operatorname{SMAPE} =
\frac{100\%}{n}
\sum_{i=1}^{n}
\frac{2|y_i-\hat{y}_i|}
{|y_i|+|\hat{y}_i|}
\]

Where:

- \(y_i\) is the actual product price.
- \(\hat{y}_i\) is the predicted product price.
- \(n\) is the number of observations.

Lower SMAPE indicates better predictions. When both actual and predicted values are zero, implementations should explicitly handle the zero denominator.

### Why SMAPE?

- It expresses prediction error in relative rather than absolute terms.
- It treats overprediction and underprediction symmetrically in the formula.
- It makes errors across different price scales easier to compare.

## End-to-End Workflow

The following commands reflect the modular script structure described in the project notes. Check the actual script arguments and available files in your repository before running them.

### 1. Environment Setup

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Download Product Images

```bash
python src/download_images.py \
  --input student_resource/dataset/train.csv \
  --out_dir images/train \
  --workers 8
```

### 3. Extract Embeddings

```bash
python src/extract_embeddings.py \
  --csv student_resource/dataset/train.csv \
  --image_dir images/train \
  --out_dir embeddings/train
```

### 4. Train a Baseline Model

```bash
python src/train_baseline.py \
  --train_csv student_resource/dataset/train.csv \
  --emb_dir embeddings/train \
  --out_dir models
```

### 5. Generate Predictions

```bash
python src/predict.py \
  --model models/baseline_lgb.pkl \
  --test_csv student_resource/dataset/test.csv \
  --emb_dir embeddings/test \
  --out submissions/test_out.csv
```

> **Important:** These commands describe the modular pipeline in the project notes. The exact command-line interfaces, model filenames, and feature formats must match the code in the checked-out repository. The original experimental notebooks and the modular LightGBM pipeline should not be assumed to be identical implementations.

## Repository Structure

A suggested modular organization is:

```text
.
├── student_resource/
│   └── dataset/
│       ├── train.csv
│       ├── test.csv
│       └── sample_test.csv
│
├── src/
│   ├── download_images.py
│   ├── extract_embeddings.py
│   ├── features.py
│   ├── train_baseline.py
│   └── predict.py
│
├── notebooks/
│   └── experiments.ipynb
│
├── images/
│   ├── train/
│   └── test/
│
├── embeddings/
│   ├── train/
│   └── test/
│
├── models/
├── submissions/
├── amazon_ml_assets/
│   └── amazon_ml_architecture.png
│
├── requirements.txt
├── README.md
└── LICENSE
```

This is a suggested layout based on the documented scripts and artifacts; retain the actual filenames and folders used by your repository.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | NumPy, Pandas |
| Classical ML | Scikit-learn |
| Text Processing | TF-IDF, SVD |
| NLP / Transformers | BERT, Hugging Face Transformers, PEFT/LoRA, Sentence Transformers |
| Computer Vision | TensorFlow / Keras, EfficientNet, ResNet, CLIP, BLIP |
| Gradient Boosting | XGBoost, LightGBM, CatBoost |
| Deep Learning | TensorFlow, Keras, PyTorch |
| Experiment Tracking | Weights & Biases (W&B) |
| Execution Environment | Kaggle GPUs and other available GPU environments |

## Limitations and Reproducibility

- The final notebook outputs and some model artifacts were lost during cleanup.
- The available record contains summary-level results rather than complete training logs.
- The exact hyperparameters, random seeds, fold assignments, and ensemble weights for the best experiment are not available in the summary.
- GPU resource limitations restricted additional fine-tuning and experimentation.
- The different model configurations documented here represent separate experiments or pipeline directions, not one combined trained model.
- The approximate 45% validation SMAPE is the best measured result retained in the experiment summary; it should be reproduced before being presented as a verified benchmark.

## Future Improvements

1. **Improve Validation Methodology:** Preserve fold assignments, random seeds, model checkpoints, and complete metric logs.
2. **Improve Text Representations:** Compare TF-IDF/SVD, MiniLM, and fine-tuned transformer embeddings under the same validation split.
3. **Improve Visual Representations:** Compare EfficientNetV2B0 and CLIP embeddings with identical preprocessing and evaluation.
4. **Explore Multimodal Fusion:** Test concatenation, gated fusion, and residual MLP architectures.
5. **Improve Structured Features:** Strengthen brand, category, unit, and quantity extraction.
6. **Tune Ensemble Weights:** Optimize blending weights using out-of-fold predictions rather than validation-set guesswork.
7. **Improve Image Robustness:** Use consistent fallback handling and track missing/corrupted-image rates.
8. **Improve Interpretability:** Use feature importance and suitable explainability methods to understand which catalog attributes influence price predictions.
9. **Improve Experiment Tracking:** Save configurations, metrics, checkpoints, and artifacts using W&B or an equivalent tool.

## References

- [Amazon ML Challenge 2025](https://unstop.com/competition/amazon-ml-challenge-2025)
- [CLIP Paper](https://arxiv.org/abs/2103.00020)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [Sentence Transformers Documentation](https://www.sbert.net/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [PEFT Documentation](https://huggingface.co/docs/peft/)

## License

Add or retain the license that actually applies to this repository. The project notes mention MIT; verify that a `LICENSE` file is present and that all included code and model assets are compatible before publishing.

---

**Amazon ML Challenge 2025 — Smart Product Pricing**

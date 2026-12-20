# 🫁 Tuberculosis (TB) Chest X-Ray Classification

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-Deep%20Learning-FF6F00?logo=tensorflow&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-5C3EE8?logo=opencv&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white) ![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end **Computer Vision & Medical Imaging** pipeline for automated Tuberculosis (TB) screening from chest radiographs. This project combines rigorous **Exploratory Data Analysis (EDA)**, **statistical image quality auditing**, **transfer learning (ResNet34)**, **explainable AI (Grad-CAM)**, and an interactive **Streamlit** dashboard for real-time inference and model diagnostics.

> ⚠️ **Medical Disclaimer:** *This project is intended strictly for research and educational purposes. It is not a certified medical device and must not be used as a substitute for professional clinical diagnosis.*

---

## 📑 Table of Contents

 1. [Project Architecture](#-project-architecture)
 2. [Data Source Analysis](#-data-source-analysis)
 3. [Data EDA (Exploratory Data Analysis)](#-data-eda-exploratory-data-analysis)
 4. [Image Analysis & Quality Auditing](#-image-analysis--quality-auditing)
 5. [Model Structure](#-model-structure)
 6. [Training Parameters](#-training-parameters)
 7. [Training Results Analysis](#-training-results-analysis)
 8. [Model Results & Error Analysis](#-model-results--error-analysis)
 9. [Installation & Usage](#-installation--usage)
10. [Author & Signature](#-author--signature)

---

## 🏗 Project Architecture

```text
TB-Chest-Xray-Classifier/
├── TB_Chest_Radiography_Database/   # Raw image directories (Normal / Tuberculosis)
├── Normal_metadata.xlsx             # Metadata for Normal radiographs
├── Tuberculosis_metadata.xlsx       # Metadata for TB radiographs
├── app.py                           # Interactive Streamlit web application
├── artifacts/                       # Generated pipeline outputs
│   ├── tb_resnet34_dense.keras      # Saved best Keras model
│   ├── run_config.json              # Hyperparameters & decision threshold
│   ├── training_log.csv             # Per-epoch training & validation history
│   ├── metrics.csv                  # Evaluation metrics (Val & Test splits)
│   ├── predictions.csv              # Model probability outputs
│   ├── quality_stats.csv            # Per-image statistical quality metrics
│   ├── removed_duplicates.csv       # Log of de-duplicated / conflicting images
│   └── plots/                       # EDA, Curves, Confusion Matrix & Grad-CAM figures
└── README.md                        # Project documentation
```

---

## 🗄 Data Source Analysis

* **Dataset:** TB Chest Radiography Database accompanied by structured Excel metadata (`Normal_metadata.xlsx` and `Tuberculosis_metadata.xlsx`).
* **Target Classes:** Binary classification task mapping `Normal` $\rightarrow 0$ and `Tuberculosis` $\rightarrow 1$.
* **Data Integrity & Leakage Prevention:**
  * Automated file existence verification against metadata records (`FILE NAME`, `FORMAT`, `SIZE`).
  * **Exact Duplicate & Label-Conflict Removal:** Every resized grayscale image is hashed using `MD5`. Exact duplicate copies are dropped, and hash groups with conflicting ground-truth labels are purged entirely to eliminate label noise and prevent data leakage across splits.
  * Logged artifacts: `removed_duplicates.csv`.

---

## 📊 Data EDA (Exploratory Data Analysis)

* **Class Imbalance:** The raw dataset exhibits a significant class imbalance of approximately **5 : 1 (Normal : Tuberculosis)**.
* **Stratified Splitting Strategy:** To preserve class proportions across all evaluation phases, data is partitioned using a stratified **70% Train / 15% Validation / 15% Test** split (`random_state=42`).
* **Artifacts Generated:** `eda_class_summary.csv`, `split_summary.csv`, `splits.csv`, `eda_class_balance.png`, and `split_distribution.png`.

---

## 🔬 Image Analysis & Quality Auditing

All image ingestion, grayscale conversion, and resizing are executed natively via **OpenCV** (`cv2.IMREAD_UNCHANGED` $\rightarrow$ single-channel 8-bit grayscale $\rightarrow$ `INTER_AREA` downsampling to `128x128`).

Before modeling, every image at its original resolution undergoes a statistical quality audit:

| Quality Metric | Computation / Purpose |
| :--- | :--- |
| **Mean Brightness** | Average pixel intensity (detects under/over-exposed X-rays via robust z-score). |
| **Contrast (`std`)** | Standard deviation of pixel intensities (flags blank or flat images where $\sigma < 5$). |
| **Dynamic Range** | Difference between $99\text{th}$ and $1\text{st}$ intensity percentiles ($p_{99} - p_1$). |
| **Sharpness** | Log-variance of the Laplacian operator ($\log(1 + \text{Var}(\nabla^2 I))$) to detect blur. |
| **Entropy** | Shannon entropy of the pixel intensity histogram to measure information density. |
| **Saturation** | Percentage of near-black ($\le 5$) and near-white ($\ge 250$) clipped pixels. |

* **Statistical Hypothesis Testing:** Each quality metric is evaluated against the target label using the **Mann–Whitney U test** and univariate **ROC-AUC** (`quality_by_class_tests.csv`) to detect potential *shortcut learning* (i.e., whether the classes differ in acquisition quality rather than lung pathology).
* **Cleaning Policy:** Strictly blank images ($\sigma < 5$) are removed. Blurry, low-contrast, or exposure-flagged radiographs are **retained** to reflect real-world clinical variance, while remaining flagged for post-hoc error analysis.

---

## 🧠 Model Structure

A **Transfer Learning** architecture built with **TensorFlow/Keras** and `image-classifiers` (`ResNet34` pre-trained on ImageNet):

```text
Input Layer: Grayscale Chest X-Ray (128 × 128 × 1) [0–255 float32]
   │
   ▼
Data Augmentation (Training Only):
   ├── RandomRotation (±4%)
   ├── RandomZoom (±10%)
   └── RandomTranslation (±5% height/width)
   │
   ▼
Channel Adapter: Concatenate [x, x, x] → (128 × 128 × 3)
   │
   ▼
Backbone: ResNet34 (ImageNet Weights, Frozen)
   │  (Input normalized internally via Backbone BatchNorm)
   ▼
GlobalAveragePooling2D → 512-dimensional feature vector
   │
   ▼
Dense(256, activation='relu') → Dropout(0.3)
   │
   ▼
Dense(128, activation='relu') → Dropout(0.3)
   │
   ▼
Output Layer: Dense(1, activation='sigmoid') → P(Tuberculosis)
```

---

## ⚙ Training Parameters

To handle the **5:1 class imbalance**, training uses dynamically computed inverse-frequency **class weights**:

$$
w_c = \frac{N_{\text{train}}}{2 \cdot N_c}
$$

| Hyperparameter | Value / Configuration |
| :--- | :--- |
| **Input Resolution** | `128 × 128 × 1` (Grayscale) |
| **Batch Size** | `8` |
| **Max Epochs** | `10` |
| **Optimizer** | `Adam` |
| **Initial Learning Rate** | `1e-3` |
| **Loss Function** | `Binary Cross-Entropy` |
| **Regularization** | `Dropout(0.3)` + Light Geometric Augmentation |
| **Checkpoint Monitor** | `val_pr_auc` (Mode: `max`, more informative than accuracy under imbalance) |
| **Early Stopping** | Patience = `5` epochs (restores best weights) |
| **LR Scheduler** | `ReduceLROnPlateau` (`val_loss`, factor=`0.5`, patience=`3`, `min_lr=1e-6`) |
| **Random Seed** | `42` |

---

## 📈 Training Results Analysis

Training dynamics are logged per epoch in `artifacts/training_log.csv` and visualized via `training_curves.png` and the Streamlit dashboard's **Training** tab:

* **Tracked Metrics:** Loss, ROC-AUC, PR-AUC (Average Precision), Recall (Sensitivity), Precision, and Binary Accuracy across both training and validation sets.
* **Best Model Selection:** Model checkpointing prioritizes **Validation PR-AUC** to ensure optimal detection of the minority class (Tuberculosis) without inflating false positives.
* **Learning Rate Adaptation:** `ReduceLROnPlateau` dynamically halves the learning rate when validation loss plateaus, stabilizing convergence.

---

## 🎯 Model Results & Error Analysis

Rather than relying on an arbitrary `0.50` probability cutoff, the decision threshold is calibrated on the **Validation set** using **Youden's J Statistic**:

$$
J = \text{Sensitivity} + \text{Specificity} - 1
$$

### Evaluation Framework

All test-set performance metrics (recorded in `artifacts/metrics.csv`) are computed on the held-out **15% Test Set** with **1,000-iteration bootstrap 95% confidence intervals** for ROC-AUC and F1-Score:

* **Discrimination:** ROC-AUC, PR-AUC (Average Precision), and Threshold Sweep curves (`threshold_sweep_test.png`).
* **Classification:** Sensitivity (TB Recall), Specificity, Precision, F1-Score, Balanced Accuracy, and Matthews Correlation Coefficient (MCC).
* **Calibration:** Brier Score Loss and Reliability Diagrams (`probability_and_calibration.png`).

### Error Analysis & Explainability (Grad-CAM)

* **Failure Mode Audit:** Misclassified test images are isolated in `misclassified_test.csv` and grouped into False Negatives (`errors_false_negatives.png`) and False Positives (`errors_false_positives.png`), ranked by prediction confidence.
* **Quality vs. Error Correlation:** Error rates are cross-tabulated against image quality flags (`any_flag`) to verify whether model failures stem from acquisition artifacts.
* **Grad-CAM Interpretability:** Gradient-weighted Class Activation Mapping (`gradcam_examples.png`) visualizes spatial attention across True Positives, True Negatives, False Positives, and False Negatives using pre-sigmoid logits to prevent gradient saturation.

---

## 🚀 Installation & Usage

### 1. Install Dependencies

```bash
pip install tensorflow opencv-python pandas numpy scipy scikit-learn matplotlib seaborn tqdm openpyxl image-classifiers streamlit
```

*(Note: If using TensorFlow $\ge$ 2.16 and `image-classifiers` raises an import error, install `tf_keras` and set `TF_USE_LEGACY_KERAS=1`.)*

### 2. Launch the Interactive Streamlit Dashboard

```bash
streamlit run app.py
```

The dashboard provides three interactive workspaces:

1. **🔍 Predict:** Upload any Chest X-ray (PNG/JPG/TIF/BMP) for real-time grayscale preprocessing and TB probability inference.
2. **📊 Data EDA & Image Analysis:** Explore class distributions, split integrity, statistical quality tests, histograms, and notebook artifacts.
3. **📈 Model Results:** Inspect training curves, interactive decision threshold sliders, ROC/PR curves, calibration plots, error audits, and Grad-CAM heatmaps.

---

## ✍️ Author & Signature

**Sandesh Kalambe**\
*AI Software Developer | Pune, India*

* **Email:** [sanpkalambe@gmail.com](mailto:sanpkalambe@gmail.com)
* **LinkedIn:** [linkedin.com/in/sandeshkalambe04](https://www.linkedin.com/in/sandeshkalambe04)
* **GitHub:** [github.com/SandeshPK](https://github.com/SandeshPK)

---

*Built with a focus on reproducible medical imaging pipelines, statistical rigor, and explainable AI.*\
*License: Distributed under the MIT License.*
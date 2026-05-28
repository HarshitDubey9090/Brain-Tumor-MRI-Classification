# 🧠 Brain Cancer MRI Classification

A deep learning pipeline for classifying brain cancer MRI scans into three categories — **Glioma**, **Meningioma**, and **Tumor** — achieving **99.56% accuracy** using transfer learning with EfficientNetB0.

---

## 📌 Project Overview

This project builds and compares two CNN architectures on raw MRI images:

| Model | Val Accuracy |
|---|---|
| Custom CNN (baseline) | 76.30% |
| EfficientNetB0 — Phase 1 (frozen base) | 97.02% |
| EfficientNetB0 — Phase 2 (fine-tuned) | **99.56%** |

---

## 🗂️ Dataset

- **Source:** Brain Cancer raw MRI data
- **Classes:** `brain_glioma` · `brain_menin` · `brain_tumor`
- **Total images:** 6,056
- **Split:** 70% train / 15% val / 15% test (4,237 / 907 / 912)
- **Input size:** 224 × 224 RGB

---

## 🏗️ Project Structure

```
brain-tumor-classification/
│
├── BRAIN_TUMOR_1.ipynb          # Main notebook (end-to-end pipeline)
│
├── models/
│   ├── best_cnn_model.h5        # Saved Custom CNN
│   ├── efficientnet_phase1.keras
│   └── efficientnet_phase2.keras  ← Best model
│
├── outputs/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── roc_curves.png
│   ├── gradcam_heatmaps.png
│   ├── tsne_visualization.png
│   ├── final_dashboard.png
│   └── model_verification.png
│
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/brain-tumor-classification.git
cd brain-tumor-classification
```

### 2. Install dependencies

```bash
pip install tensorflow numpy pandas matplotlib seaborn opencv-python scikit-learn
```

> **NumPy version note:** This project requires `numpy==1.26.x` for TensorFlow compatibility.

### 3. Prepare the dataset

Download the [Brain Cancer MRI dataset](https://www.kaggle.com/) and place it as:

```
archive/
└── Brain_Cancer raw MRI data/
    └── Brain_Cancer/
        ├── brain_glioma/
        ├── brain_menin/
        └── brain_tumor/
```

Update the `DATASET_PATH` variable in the notebook to point to your local path.

---

## 🚀 Pipeline Walkthrough

The notebook is organized into **7 stages**:

### Stage 1 — Dataset Exploration
- Verifies library versions (TensorFlow, OpenCV, NumPy, etc.)
- Counts images per class and plots a bar chart
- Displays 5 sample MRI images per class
- Analyzes pixel intensity distributions and image size statistics

### Stage 2 — Data Splitting
- Splits the dataset 70/15/15 into `train/val/test` folders
- Uses `random.seed(42)` for reproducibility

### Stage 3 — Data Augmentation & Generators
- Training augmentation: rotation, shift, zoom, flip, brightness
- Val/test: rescale only
- Uses `ImageDataGenerator.flow_from_directory()`

### Stage 4 — Custom CNN (Baseline)
- 4 convolutional blocks with BatchNorm + Dropout
- GlobalAveragePooling → Dense(100) → Dense(128) → Softmax(3)
- Trained with class weights, EarlyStopping, ReduceLROnPlateau

### Stage 5 — EfficientNetB0 Transfer Learning
- **Phase 1:** Base frozen, head trained for 15 epochs (→ ~97%)
- **Phase 2:** Top 50 layers unfrozen, fine-tuned at `lr=1e-4` (→ ~99.56%)
- EfficientNet preprocessing built **inside** the model via a Lambda layer

### Stage 6 — Evaluation & Explainability
- Confusion matrix (counts + normalized %)
- Per-class classification report (precision, recall, F1)
- Multi-class ROC curves with AUC scores
- **Grad-CAM** heatmaps showing where the model focuses in each MRI scan
- Wrong prediction analysis

### Stage 7 — Feature Visualization & Verification
- **t-SNE** of deep features extracted from the penultimate Dense layer
- Final dashboard combining all metrics
- Live inference verification on 2 images per class

---

## 📊 Results

### Confusion Matrix
The model achieves near-perfect separation across all three classes on the test set.

### Per-class Test Accuracy

| Class | Accuracy |
|---|---|
| brain_glioma | ~99–100% |
| brain_menin | ~99–100% |
| brain_tumor | ~99–100% |

### ROC-AUC
Macro AUC consistently above **0.999** across all classes.

---

## 🔍 Grad-CAM Explainability

Grad-CAM visualizations confirm the model attends to clinically relevant regions in the MRI scan rather than background artifacts.

---

## 🛠️ Key Design Decisions

- **No `rescale=1./255`** for EfficientNet — the model includes `efficientnet.preprocess_input` internally, avoiding a common training/inference mismatch bug.
- **Class weights** computed with `sklearn`'s `compute_class_weight("balanced")` to handle any class imbalance.
- **Two-phase fine-tuning** for stable transfer learning: freeze → train head → unfreeze top layers → fine-tune.

---

## 📦 Requirements

```
tensorflow>=2.12
numpy==1.26.*
pandas
matplotlib
seaborn
opencv-python
scikit-learn
```

---

## 📄 License

This project is for educational and research purposes.

---

## 🙏 Acknowledgements

- Dataset: Brain Cancer MRI scans
- Model backbone: [EfficientNetB0](https://arxiv.org/abs/1905.11946) (Tan & Le, 2019)
- Explainability: [Grad-CAM](https://arxiv.org/abs/1610.02391) (Selvaraju et al., 2017)

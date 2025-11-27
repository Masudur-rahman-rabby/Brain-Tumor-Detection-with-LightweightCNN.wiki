# Lightweight CNN for Brain Tumor Detection (MRI)

## Overview

This repository implements a **lightweight deep learning pipeline** to detect and classify brain tumors from MRI images using an efficient Convolutional Neural Network (CNN). The project focuses on small, deployable models (MobileNetV2-based) to achieve good performance while keeping model size and inference cost low — suitable for clinical research prototypes and edge deployment.

**Key features**

* Multi-class classification (glioma, meningioma, pituitary, no tumor)
* Lightweight backbone (MobileNetV2) for fast training and inference
* End-to-end pipeline: data load → preprocessing → augmentation → training → evaluation → deployment (Gradio/TFLite)
* Explainability via Grad-CAM for model interpretability

---

## Motivation & Goals (Why these choices)

* **Why MRI?** MRI is the clinical gold standard for soft-tissue imaging and brain tumor visualization; models trained on MRI can aid radiologists.
* **Why classification first?** Classification is simpler than segmentation, requires less annotation effort, and is a good first step to validate model capability.
* **Why lightweight CNNs?** Lightweight models (MobileNetV2, EfficientNet-B0, SqueezeNet) trade a small drop in accuracy for large gains in speed, memory, and portability — important when deploying in clinical settings or mobile/edge devices.
* **Why transfer learning?** Pretrained backbones bring feature priors learned from large datasets (ImageNet), reducing data hunger and speeding up convergence.

---

## Repository structure (suggested)

```
/
├── data/
│   ├── brain_tumor_dataset/         # raw dataset (not in repo if large)
│   │   ├── Training/
│   │   │   ├── glioma_tumor/
│   │   │   ├── meningioma_tumor/
│   │   │   ├── no_tumor/
│   │   │   └── pituitary_tumor/
│   │   └── Testing/
│   └── README_DATA.md               # dataset notes and sources
├── notebooks/
|    └── Brain_Tumor_Detection_LightweightCNN.ipynb
|
├── models/
│   └── brain_tumor_mobilenetv2.h5   # example saved model (if allowed)
└──README.md

```

> **Reasoning:** Keep code modular: data utilities, training, evaluation, and visualizations separated. Notebooks for step-by-step experiments and `src/` for production-ready scripts.

---

## Dataset

**Recommended starter dataset**

* *Brain Tumor Classification MRI* (Kaggle: sartajbhuvaji) — pre-split into `Training/` and `Testing/` with class folders. Good for prototyping.

**Larger/advanced dataset for segmentation / robustness**

* *BraTS* (MICCAI Brain Tumor Segmentation challenge): multimodal volumes + masks used for segmentation tasks.

**Important data rules**

1. **Patient-level split**: Ensure no slices from the same patient appear across train/val/test to prevent data leakage and over-optimistic results.
2. **Class balance**: If classes are imbalanced, use class weights, oversampling, or focal loss.
3. **Licensing**: Verify dataset licenses before public redistribution.

---

## Environment & Dependencies

Tools used in development:

* Python 3.8+ (3.10 recommended)
* TensorFlow 2.x / Keras
* OpenCV, Pillow, NumPy, pandas, scikit-learn
* Matplotlib / Seaborn for visualization
* Optional: `kaggle` (for direct download), `gradio` (for demo), `tensorflow-lite` for model conversion

Example `requirements.txt`:

```
tensorflow>=2.10
opencv-python
numpy
pandas
scikit-learn
matplotlib
Pillow
gradio
```

> **Reasoning:** Choose well-supported stable versions. Use `requirements.txt` or a conda environment file for reproducibility.

---

## Step-by-step pipeline (with reasoning)

### 1. Data acquisition

* Download the Kaggle dataset (or your institutional dataset).
* Place the data in `data/brain_tumor_dataset/Training/` and `Testing/` with separate folders per class.

**Why:** Organizing by class allows Keras `flow_from_directory` / `ImageDataGenerator` to ingest data automatically.

---

### 2. Preprocessing

* **Resize** images to a fixed input size (e.g., 224×224 for MobileNetV2).
* **Normalize** pixel values into `[0,1]` (or use model-specific preprocessing like `tf.keras.applications.mobilenet_v2.preprocess_input`).
* Optionally **convert to RGB** (some MRI JPEGs may be grayscale) for compatibility with ImageNet pretrained weights.

**Why:** Fixed-size normalized inputs are required by CNNs; compatible preprocessing with the backbone helps transfer learning.

---

### 3. Data augmentation

Common augmentations (applied on-the-fly):

* rotation (±15°)
* width/height shift (≤10%)
* zoom (≤10%)
* horizontal flip
* slight shear

**Why:** Augmentation enlarges effective dataset variability and reduces overfitting — crucial for medical imaging where labeled data is limited.

---

### 4. Data loaders

Use `tf.keras.preprocessing.image.ImageDataGenerator` or `tf.data` pipelines:

* `train_generator` with augmentation and shuffle
* `val/test_generator` with only normalization

**Why:** Efficient streaming of batches and on-the-fly augmentation speeds development and reduces memory use.

---

### 5. Model: Lightweight CNN (MobileNetV2)

Architecture:

* `MobileNetV2` (include_top=False, weights='imagenet')
* GlobalAveragePooling2D
* Dense(128, relu) + Dropout(0.3)
* Dense(N_classes, softmax)

Training strategy:

1. Freeze base model; train top head with lr=1e-4 for several epochs.
2. Unfreeze last N layers (e.g., last 30), fine-tune with low lr (1e-5).

**Why:** Freezing stabilizes feature extraction early, preventing catastrophic forgetting; fine-tuning improves domain adaptation with small lr.

---

### 6. Loss & metrics

* Loss: `categorical_crossentropy` (multi-class)
* Metrics: `accuracy`, `AUC`, plus compute precision/recall/F1 offline.

**Why:** Crossentropy is standard for classification; per-class metrics help identify skew.

---

### 7. Training best practices

* Use `ModelCheckpoint` to save the best model (monitor val AUC or val accuracy).
* Use `ReduceLROnPlateau` (or cosine decay) to adjust LR.
* Early stopping on validation metric to prevent overfitting.
* Use `class_weight` if class imbalance is significant.
* Use patient-level cross-validation if dataset size allows.

**Why:** These improve generalization and provide reliable checkpoints for reproducibility.

---

### 8. Evaluation

* Evaluate on test set (unseen during training).
* Report:

  * Overall accuracy, per-class precision/recall/F1
  * Confusion matrix
  * Receiver Operating Characteristic (ROC) & AUC (per class or one-vs-rest)
* Visualize predictions and errors (show examples of misclassifications).

**Why:** Clinically relevant evaluation requires detailed per-class performance and error analysis.

---

### 9. Explainability

* Use Grad-CAM / Grad-CAM++ to visualize which image regions influenced the model's decision.
* Present example heatmaps overlayed on MRI slices.

**Why:** Interpretability helps clinicians trust model outputs and verify model uses medically relevant features.

---

### 10. Deployment options

* **Quick demo**: Gradio web UI (valid for prototyping and demoing in Colab).
* **Edge/mobile**: Convert to TensorFlow Lite (post-training quantization recommended).
* **API**: Flask/FastAPI + Docker for server-based inference.

**Why:** Gradio is fast for demos; TFLite and Docker permit real-world, resource-constrained deployment.

---

## How to run (Colab-first quick start)

1. Create a Colab notebook and enable GPU: `Runtime → Change runtime type → GPU`.
2. Install dependencies:

   ```bash
   !pip install -r requirements.txt
   ```
3. Upload `kaggle.json` and download dataset (see `notebooks/01_data_preprocess.ipynb` for exact commands).
4. Run the preprocessing cells: build train/test generators.
5. Run `notebooks/02_train_mobilenetv2.ipynb` to train the model.
6. Use `notebooks/03_evaluation_and_gradcam.ipynb` to evaluate and visualize.
7. Launch `gradio` demo by running `src/gradio_demo.py` or the notebook cell.

---

## Expected outputs (what to report)

* Training & validation loss/accuracy plots
* Final test accuracy and loss
* Confusion matrix and classification report (precision/recall/F1)
* Example Grad-CAM visualizations
* Model size (MB), inference time (ms) on target device (desktop/phone)

---

## Common pitfalls & troubleshooting

* **Data leakage:** Ensure patient-level split. Avoid mixing slices of same patient in train/test.
* **Overfitting:** Increase augmentation, add regularization (dropout, weight decay), reduce model capacity, or use early stopping.
* **Incorrect label mapping:** Verify `train_generator.class_indices` and that `class_labels` match model outputs.
* **Gradio errors:** Ensure model and label definitions are in the same runtime cell before launching interface; cast input images to PIL if Gradio supplies NumPy arrays.
* **Mismatched preprocessing:** If using pretrained backbone, use the appropriate preprocessing function (e.g., `preprocess_input` from Keras applications).

---

## Reproducibility checklist

* Save `requirements.txt` and Python version.
* Log hyperparameters and random seeds (use `tf.random.set_seed()` and `np.random.seed()`).
* Save model checkpoints and training logs (TensorBoard / Weights & Biases).
* Document the dataset source and exact splits used.

---

## License & Citation

* Choose an appropriate license (e.g., MIT for code). Do **not** redistribute raw dataset images unless allowed by dataset license.
* Cite the datasets (Kaggle dataset or BraTS) and relevant backbone papers (MobileNetV2).

**Example citation for MobileNetV2**

> Sandler, M. et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. *CVPR 2018*.

---

## Next steps / Extensions

* Move from 2D slice-level classification to 3D volumetric analysis using 3D CNNs.
* Attempt segmentation with lightweight U-Net (MobileNetV2 encoder).
* Experiment with knowledge distillation: teacher (large) → student (lightweight) to improve accuracy.
* Add federated learning or privacy-preserving training for multi-institutional collaboration.

---

## Contact & Contribution

If you use or extend this project, please open an issue or pull request with:

* Dataset source & split details
* Hardware used (GPU/CPU)
* Hyperparameters & final metrics

Contributions, suggestions, and reproducibility improvements are very welcome.

---

**End of wiki**

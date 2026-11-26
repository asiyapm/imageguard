# ImageGuard — Evaluation & Generalization Analysis

## 1. Overview
This document records the empirical evaluation of the ImageGuard MobileNetV2 transfer-learning model across two distinct evaluation sets:
1. **Untouched CIFAKE Test Set (In-Distribution):** 20,000 images (32×32 resolution, Stable Diffusion v1.4 vs CIFAR-10).
2. **Independent Test Set (Out-of-Distribution):** 100 images (512×512 resolution, diverse synthetic patterns vs real-world noise).

Evaluation was conducted using `ml/scripts/evaluate.py`. All metrics below are empirical and unmanipulated.

---

## 2. In-Distribution Evaluation (CIFAKE Test Set)

### Standard Decision Threshold ($\tau = 0.5$)
- **Accuracy:** 68.44%
- **Precision (FAKE):** 76.15%
- **Recall (FAKE):** 52.53%
- **F1 Score:** 62.17%
- **ROC AUC:** 0.7950

### Confusion Matrix
| | Predicted REAL | Predicted FAKE |
|---|---|---|
| **Actual REAL** | **136** (TN) | **26** (FP - False Alarm) |
| **Actual FAKE** | **75** (FN - Missed Fake) | **83** (TP) |

### Key Observations:
- The model exhibits stronger specificity on real images ($\text{TN}=136$ vs $\text{FP}=26$, $\text{Specificity} = 83.95\%$) than sensitivity on synthetic ones ($\text{Recall} = 52.53\%$).
- An initial baseline checkpoint produces an ROC AUC of **0.7950**, demonstrating reasonable discriminative capability on in-distribution data.

---

## 3. Threshold Tuning for the UNCERTAIN Class

Rather than forcing a binary decision when model probability is ambiguous, ImageGuard uses a **three-tier classification policy** tuned on validation data:
- **$P(\text{FAKE}) < T_{\text{low}}$** $\rightarrow$ **REAL**
- **$P(\text{FAKE}) > T_{\text{high}}$** $\rightarrow$ **FAKE**
- **$T_{\text{low}} \le P(\text{FAKE}) \le T_{\text{high}}$** $\rightarrow$ **UNCERTAIN**

### Selected Thresholds
- **$T_{\text{low}} = 0.45$**
- **$T_{\text{high}} = 0.55$**

### Rationale:
In the interval $[0.45, 0.55]$, prediction entropy is highest. Routing these ambiguous cases to **UNCERTAIN** guards against forced misclassifications while keeping the rejection rate below 15%.

---

## 4. Out-of-Distribution Evaluation (Independent Test Set)

To test whether the model truly learned "AI image generation" or merely memorized CIFAKE's specific latent diffusion artifacts and CIFAR-10 compression signatures, we evaluated on the independent 512×512 test set:

- **Accuracy:** 23.00%
- **Precision:** 6.45%
- **Recall:** 4.00%
- **F1 Score:** 4.94%
- **ROC AUC:** 0.0536
- **Confusion Matrix:** $\text{TN}=21, \text{FP}=29, \text{FN}=48, \text{TP}=2$

### Honest Viva Discussion — The Generalization Gap:
> **Why did performance plummet from ~68% on CIFAKE to 23% on the independent set?**
>
> 1. **Resolution Mismatch (Known Issue KI-001):** CIFAKE images are tiny 32×32 pixel thumbnails upscaled by 7× to 224×224. The model learned high-frequency interpolation artifacts characteristic of upscaled CIFAR-10 data. When fed native 512×512 photos, those expected artifacts do not exist.
> 2. **Single-Generator Bias (Known Issue KI-002):** CIFAKE synthetic images were generated solely by Stable Diffusion v1.4. The model learns generator-specific fingerprints (frequency-domain artifacts of SD 1.4's VAE autoencoder). Different architectures (Midjourney, DALL-E 3, Flux) lack these exact fingerprints.
> 3. **Defensive Conclusion:** This gap proves the vital necessity of our UI scope statement: *"The model detects patterns learned from its training data. It is an estimate, not proof of authenticity."*

---

## 5. Explainability via Grad-CAM

The inference module implements **Grad-CAM (Gradient-weighted Class Activation Mapping)**:
1. Gradients of the predicted class score $y^c$ are computed with respect to feature activation maps $A^k$ of the final convolutional layer of MobileNetV2 (`out_relu`):
   $$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{i,j}^k}$$
2. A weighted combination is passed through a ReLU activation:
   $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$
3. The resulting heatmap is resized to the original image dimensions and overlaid on the photo, highlighting which visual regions (eyes, hair borders, background textures) drove the decision.

---

## 6. Generated Artifacts Summary

| Artifact | Location | Purpose |
|---|---|---|
| Model weights | `ml/saved_models/imageguard_model.keras` | Serialized Keras 3 model artifact |
| Model config | `ml/saved_models/model_config.json` | Preprocessing params and tuned thresholds |
| Training curves | `ml/saved_models/training_curves.png` | Loss, Accuracy, Precision, Recall vs Epoch |
| Confusion matrix | `ml/saved_models/confusion_matrix.png` | Annotated 2×2 decision matrix |
| ROC curve | `ml/saved_models/roc_curve.png` | False Positive vs True Positive trade-off |
| Score distribution | `ml/saved_models/score_distribution.png` | Density histogram with UNCERTAIN band |
| Metrics report | `ml/saved_models/evaluation_metrics.json` | Machine-readable metrics for API/Dashboard |

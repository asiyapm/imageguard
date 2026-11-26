# ImageGuard — Model Specification & Architecture

## 1. Overview
The ImageGuard classifier is a binary transfer-learning model based on **MobileNetV2**, pre-trained on ImageNet. It classifies images into two underlying classes:
- **0: REAL** (authentic photographs)
- **1: FAKE** (AI-generated synthetic images)

The model output is a single float between `0.0` and `1.0` produced by a **sigmoid** activation neuron, representing the estimated probability that the image is AI-generated: $P(\text{FAKE})$.

---

## 2. Layer-by-Layer Architecture

```
Input: Tensor (batch_size, 224, 224, 3), scaled to [-1.0, +1.0]
  │
  ▼
MobileNetV2 Base (Pre-trained on ImageNet, include_top=False)
  ├─ 88 Depthwise Separable Convolutional blocks & Inverted Residuals
  ├─ Non-trainable (Frozen base during Stage 1)
  └─ Output shape: (batch_size, 7, 7, 1280)
  │
  ▼
GlobalAveragePooling2D
  ├─ Computes spatial average across each 7×7 feature map
  └─ Output shape: (batch_size, 1280)
  │
  ▼
Dropout (rate=0.5)
  ├─ Regularization: randomly drops 50% of activation units during training
  └─ Active ONLY during training; disabled during inference
  │
  ▼
Dense (units=1, activation='sigmoid')
  ├─ Trainable parameters: 1,280 weights + 1 bias = 1,281
  └─ Output shape: (batch_size, 1) — bounds: [0.0, 1.0]
```

### Parameter Breakdown
- **Total parameters:** 2,259,265 (8.62 MB)
- **Trainable parameters (Stage 1 - Head only):** 1,281 (5.00 KB)
- **Non-trainable parameters (Frozen base):** 2,257,984 (8.61 MB)
- **Trainable parameters (Stage 2 - Fine-tuning top 20 layers):** 1,196,161

---

## 3. Training Strategy & Optimization

### Stage 1: Feature Extraction (Default)
- **Base model:** Frozen (`trainable = False`)
- **Optimizer:** Adam ($\text{learning\_rate} = 10^{-3}$)
- **Loss function:** Binary Cross-Entropy
$$\mathcal{L}(y, \hat{y}) = - [y \log \hat{y} + (1 - y) \log (1 - \hat{y})]$$
- **Epochs:** Up to 15 epochs with early stopping

### Stage 2: Fine-Tuning (Optional)
- Applied only if Stage 1 convergence plateaus and validation gains are measurable without overfitting.
- Unfreezes the top 20 layers of MobileNetV2 while keeping Batch Normalization layers frozen.
- **Optimizer:** Adam with reduced learning rate ($\text{learning\_rate} = 10^{-5}$) to prevent catastrophic forgetting.

### Callbacks & Safeguards
1. **ModelCheckpoint:** Saves the best model based strictly on minimum `val_loss` to `ml/saved_models/imageguard_model.keras`.
2. **EarlyStopping:** Halts training if `val_loss` does not improve for 5 consecutive epochs (`patience=5`), restoring the best weights.
3. **ReduceLROnPlateau:** Multiplies learning rate by 0.2 if `val_loss` stagnates for 2 epochs (`patience=2, min_lr=1e-6`).

---

## 4. Reproducibility & Seeds
Deterministic seeds are fixed across all random generators:
- `PYTHONHASHSEED = 42`
- `random.seed(42)`
- `numpy.random.seed(42)`
- `tf.random.set_seed(42)`
- `validation_split` seed = 42

---

## 5. Execution Environments
1. **Google Colab / Kaggle (Recommended for GPU):**
   - Free T4 GPU completes 15 epochs in ~8–12 minutes.
   - Use notebook: `ml/notebooks/ImageGuard_Training.ipynb`.
2. **Local Machine (Windows CPU):**
   - Script: `ml/scripts/train.py`.
   - Used for smoke-testing, forward-pass verification, and inference.

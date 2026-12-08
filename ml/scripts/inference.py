"""
inference.py — Production-Grade Reusable Inference Module for ImageGuard.

DESIGN INVARIANTS:
1. Loads the .keras model ONCE at startup and keeps it in memory.
2. If model file is absent, raises ModelUnavailableError (Flask maps this to HTTP 503).
3. Preprocessing EXACTLY mirrors training (Pillow RGB -> 224x224 -> MobileNetV2 preprocess_input).
4. Handles EXIF orientation tags so rotated mobile photos aren't warped.
5. Implements three-tier classification using tuned thresholds:
     score < THRESHOLD_LOW  => REAL
     score > THRESHOLD_HIGH => FAKE
     otherwise              => UNCERTAIN
6. Computes confidence score:
     For REAL: (1 - score)
     For FAKE: score
     For UNCERTAIN: 1 - 2 * abs(score - 0.5) (higher near 0.5 where model is most unsure)
7. Extracts comprehensive image metadata for forensics inspection.
8. Computes optional Grad-CAM visual heatmaps for explainability.
"""

import os
import io
import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

# Ensure KERAS_HOME points to local project workspace cache if not set
if "KERAS_HOME" not in os.environ:
    _local_keras = Path(__file__).resolve().parent.parent.parent / ".keras"
    if _local_keras.is_dir():
        os.environ["KERAS_HOME"] = str(_local_keras)

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ─── Default Thresholds (refined on validation set in Phase 5) ─────────────
DEFAULT_THRESHOLD_LOW = 0.35   # Below this => REAL
DEFAULT_THRESHOLD_HIGH = 0.65  # Above this => FAKE
# Scores in [0.35, 0.65] => UNCERTAIN


class ModelUnavailableError(Exception):
    """Raised when the trained model artifact is missing or fails to load.
    The web layer must catch this and return HTTP 503 Service Unavailable.
    """
    pass


class ImageGuardClassifier:
    """Singleton-style classifier holding the trained model in memory."""

    def __init__(self, model_path: Optional[str | Path] = None, config_path: Optional[str | Path] = None):
        self.model_path = Path(model_path) if model_path else self._default_model_path()
        self.config_path = Path(config_path) if config_path else self.model_path.parent / "model_config.json"
        
        self.model: Optional[tf.keras.Model] = None
        self.model_mtime: Optional[float] = None
        self.threshold_low = DEFAULT_THRESHOLD_LOW
        self.threshold_high = DEFAULT_THRESHOLD_HIGH
        self.target_size = (224, 224)
        
        self._load_config()
        self._load_model()

    @staticmethod
    def _default_model_path() -> Path:
        # Resolves to ml/saved_models/imageguard_model.keras
        return Path(__file__).resolve().parent.parent / "saved_models" / "imageguard_model.keras"

    def _load_config(self) -> None:
        """Loads saved preprocessing and threshold configuration if available."""
        if self.config_path.is_file():
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                    self.target_size = (
                        cfg.get("img_height", 224),
                        cfg.get("img_width", 224),
                    )
                    if "thresholds" in cfg:
                        self.threshold_low = cfg["thresholds"].get("low", DEFAULT_THRESHOLD_LOW)
                        self.threshold_high = cfg["thresholds"].get("high", DEFAULT_THRESHOLD_HIGH)
            except Exception as e:
                print(f"[!] Warning: Could not read model config: {e}. Using defaults.")

    def _load_model(self) -> None:
        """Loads model into memory once. Raises ModelUnavailableError if missing."""
        if not self.model_path.is_file():
            self.model = None
            return

        try:
            print(f"[i] Loading ImageGuard model from: {self.model_path}")
            self.model = tf.keras.models.load_model(str(self.model_path))
            self.model_mtime = self.model_path.stat().st_mtime
            print("[✓] Model loaded and ready for inference.")
        except Exception as e:
            self.model = None
            self.model_mtime = None
            raise ModelUnavailableError(f"Failed to load model file at {self.model_path}: {e}")

    @property
    def is_ready(self) -> bool:
        """Returns True if the model is loaded and ready for inference."""
        return self.model is not None

    def ensure_ready(self) -> None:
        """Ensures the model is loaded or raises ModelUnavailableError."""
        if not self.is_ready:
            raise ModelUnavailableError(
                f"Model file not found at {self.model_path}. "
                "The ML model must be trained and placed in ml/saved_models/ before making predictions."
            )

    def preprocess_image(self, pil_image: Image.Image) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Safely preprocesses an input PIL image:
        1. Corrects EXIF orientation
        2. Converts to RGB (handles RGBA, Grayscale, CMYK, Palette)
        3. Extracts forensic metadata
        4. Resizes to (224, 224) using high-quality Lanczos resampling
        5. Scales pixels via MobileNetV2 preprocess_input to [-1.0, 1.0]

        Returns:
            (preprocessed_batch_tensor, metadata_dict)
        """
        # Extract metadata prior to destructive transforms
        metadata = {
            "format": pil_image.format or "JPEG",
            "dimensions": [pil_image.width, pil_image.height],
            "mode": pil_image.mode,
            "has_exif": bool(pil_image.getexif()),
        }

        # 1. EXIF orientation correction
        try:
            pil_image = ImageOps.exif_transpose(pil_image)
        except Exception:
            pass  # Fall back to original if EXIF is malformed

        # 2. Convert to RGB
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")

        # 3. Resize to MobileNetV2 input dimensions
        resized = pil_image.resize(self.target_size, Image.Resampling.LANCZOS)

        # 4. Convert to float numpy array [0, 255]
        img_array = np.array(resized, dtype=np.float32)

        # 5. Expand batch dimension: (224, 224, 3) -> (1, 224, 224, 3)
        img_batch = np.expand_dims(img_array, axis=0)

        # 6. Apply identical scaling as training: pixels mapped to [-1.0, 1.0]
        preprocessed = preprocess_input(img_batch)

        return preprocessed, metadata

    def predict(self, image_input: Image.Image | bytes | io.BytesIO) -> Dict[str, Any]:
        """Runs inference on a single image.

        Args:
            image_input: PIL Image, raw image bytes, or BytesIO buffer.

        Returns:
            Dictionary containing:
                - prediction: 'REAL', 'FAKE', or 'UNCERTAIN'
                - confidence: float score between 0.0 and 1.0
                - raw_score: float sigmoid output P(FAKE)
                - metadata: format, dimensions, mode, exif
                - scope_disclaimer: official scope statement
        """
        self.ensure_ready()

        # Handle different input types safely
        if isinstance(image_input, (bytes, bytearray)):
            pil_image = Image.open(io.BytesIO(image_input))
        elif isinstance(image_input, io.BytesIO):
            pil_image = Image.open(image_input)
        elif isinstance(image_input, Image.Image):
            pil_image = image_input
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")

        # Preprocess
        tensor, metadata = self.preprocess_image(pil_image)

        # Forward pass
        raw_pred = self.model.predict(tensor, verbose=0)
        raw_score = float(raw_pred[0][0])

        # Three-tier classification
        if raw_score < self.threshold_low:
            prediction = "REAL"
            prediction_label = "GENUINE PHOTO"
            confidence = round(1.0 - raw_score, 4)
        elif raw_score > self.threshold_high:
            prediction = "FAKE"
            prediction_label = "FACE-SWAPPED PHOTO"
            confidence = round(raw_score, 4)
        else:
            prediction = "UNCERTAIN"
            prediction_label = "UNCERTAIN"
            # Distance from certainty: 1.0 when exactly at 0.5 (most ambiguous)
            confidence = round(1.0 - 2.0 * abs(raw_score - 0.5), 4)

        return {
            "prediction": prediction,
            "prediction_label": prediction_label,
            "confidence": confidence,
            "raw_score": round(raw_score, 4),
            "metadata": metadata,
            "scope_disclaimer": (
                "The model detects facial manipulation patterns learned from genuine and face-swapped "
                "training images. It is a probabilistic estimate, not definitive proof of authenticity. "
                "It analyzes still facial photographs for face-swap tampering, not full-motion video streams."
            ),
        }

    def generate_gradcam(self, image_input: Image.Image | bytes) -> Optional[np.ndarray]:
        """Generates a Grad-CAM (Gradient-weighted Class Activation Mapping) heatmap
        highlighting which image regions contributed most to the prediction.

        Returns:
            RGB numpy array (uint8) of the heatmap overlay, or None if base layers unavailable.
        """
        self.ensure_ready()

        if isinstance(image_input, (bytes, bytearray)):
            pil_image = Image.open(io.BytesIO(image_input))
        else:
            pil_image = image_input

        # Ensure output heatmap matches EXIF-corrected orientation shown to users
        try:
            display_image = ImageOps.exif_transpose(pil_image)
        except Exception:
            display_image = pil_image

        tensor, _ = self.preprocess_image(display_image)

        try:
            # Locate the MobileNetV2 base and its last convolutional layer
            base_model = None
            for layer in self.model.layers:
                if "mobilenetv2" in layer.name.lower():
                    base_model = layer
                    break

            if base_model is None:
                return None

            last_conv_name = "out_relu"  # MobileNetV2 terminal activation layer
            grad_model = tf.keras.models.Model(
                inputs=[base_model.input],
                outputs=[base_model.get_layer(last_conv_name).output, base_model.output]
            )

            with tf.GradientTape() as tape:
                conv_outputs, base_output = grad_model(tensor)
                # Pass through the classification head layers using pre-sigmoid logit
                # so gradients never vanish when confidence approaches 0% or 100%.
                x = self.model.get_layer("global_avg_pool")(base_output)
                pred_layer = self.model.get_layer("prediction_sigmoid")
                kernel, bias = pred_layer.weights
                logit = tf.matmul(x, kernel) + bias
                prob = tf.sigmoid(logit[0, 0])
                # Explain whichever class was predicted (FAKE => +logit, REAL => -logit)
                loss = logit[:, 0] if float(prob) >= 0.5 else -logit[:, 0]

            # Compute gradients of predicted class score w.r.t. feature map
            grads = tape.gradient(loss, conv_outputs)
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

            conv_outputs = conv_outputs[0]
            heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
            heatmap = tf.squeeze(heatmap)

            # ReLU + min-max normalization
            heatmap = tf.maximum(heatmap, 0)
            max_val = tf.math.reduce_max(heatmap)
            if float(max_val) > 1e-10:
                heatmap = heatmap / max_val
            heatmap_np = np.clip(heatmap.numpy(), 0.0, 1.0)

            # Apply clean black-to-thermal colormap (0.0 -> black background so
            # screen-blend overlays do not wash out unactivated areas; hotspots glow cyan -> yellow -> red)
            r = np.clip((heatmap_np - 0.35) / 0.45, 0.0, 1.0)
            g = np.clip(1.0 - np.abs(heatmap_np - 0.55) / 0.35, 0.0, 1.0) * np.clip(heatmap_np / 0.25, 0.0, 1.0)
            b = np.clip(1.0 - np.abs(heatmap_np - 0.22) / 0.22, 0.0, 1.0) * np.clip(heatmap_np / 0.08, 0.0, 1.0)
            colored_map = np.stack([r, g, b], axis=-1)
            colored_uint8 = np.uint8(255 * colored_map)

            # Resize heatmap to match EXIF-corrected image dimensions
            heatmap_img = Image.fromarray(colored_uint8).resize(
                (display_image.width, display_image.height), Image.Resampling.BILINEAR
            )
            return np.array(heatmap_img)
        except Exception as e:
            print(f"[!] Grad-CAM computation skipped: {e}")
            return None


# Global singleton instance for the application
_classifier_instance: Optional[ImageGuardClassifier] = None


def get_classifier(model_path: Optional[str | Path] = None) -> ImageGuardClassifier:
    """Returns cached ImageGuardClassifier singleton, reloading only when path or file mtime changes."""
    global _classifier_instance
    target_path = Path(model_path) if model_path is not None else ImageGuardClassifier._default_model_path()
    current_mtime = target_path.stat().st_mtime if target_path.is_file() else None

    if (
        _classifier_instance is None
        or _classifier_instance.model_path != target_path
        or _classifier_instance.model_mtime != current_mtime
    ):
        _classifier_instance = ImageGuardClassifier(model_path=target_path)
    return _classifier_instance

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

try:
    import cv2
except ImportError:
    cv2 = None


# ─── Default Thresholds & Calibration (Phase 5, fitted on v2 val) ─────────
DEFAULT_THRESHOLD_LOW = 0.35   # Below this => NO SUPPORTED MANIPULATION DETECTED
DEFAULT_THRESHOLD_HIGH = 0.65  # Above this => FACE-SWAP INDICATORS DETECTED
DEFAULT_TEMPERATURE = 1.2861   # Temperature scaling on pre-sigmoid logits (T > 1 softens overconfidence)
DEFAULT_MODEL_VERSION = "v2_exp_c"
# Scores in [0.35, 0.65] => INCONCLUSIVE

DISPLAY_LABELS = {
    "REAL": "NO SUPPORTED MANIPULATION DETECTED",
    "FAKE": "FACE-SWAP INDICATORS DETECTED",
    "UNCERTAIN": "INCONCLUSIVE",
}


def _apply_temperature_scaling(raw_prob: float, temperature: float) -> float:
    """Applies temperature scaling to a sigmoid probability in logit space."""
    eps = 1e-6
    p = float(np.clip(raw_prob, eps, 1.0 - eps))
    if temperature <= 0 or abs(temperature - 1.0) < 1e-6:
        return p
    logit = float(np.log(p / (1.0 - p)))
    scaled = logit / temperature
    return float(1.0 / (1.0 + np.exp(-scaled)))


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
        self.temperature = DEFAULT_TEMPERATURE
        self.model_version = DEFAULT_MODEL_VERSION
        self.target_size = (224, 224)
        self._face_cascade = self._init_face_cascade()
        
        self._load_config()
        self._load_model()

    @staticmethod
    def _init_face_cascade():
        """Initializes OpenCV Haar cascade for optional padded face-ROI cropping."""
        if cv2 is None:
            return None
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if not cascade_path.is_file():
            return None
        cascade = cv2.CascadeClassifier(str(cascade_path))
        return None if cascade.empty() else cascade

    def _detect_face_roi(self, pil_rgb: Image.Image, margin: float = 0.35) -> Tuple[Optional[Tuple[int, int, int, int]], int]:
        """Detects faces and returns (padded_square_crop_or_None, total_face_count)."""
        if self._face_cascade is None:
            return None, 0
        w_img, h_img = pil_rgb.size
        if w_img < 64 or h_img < 64:
            return None, 0

        gray = cv2.cvtColor(np.array(pil_rgb), cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        min_side = max(36, int(min(w_img, h_img) * 0.10))
        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(min_side, min_side),
        )
        face_count = int(len(faces))
        if face_count == 0:
            return None, 0

        # Pick largest detected face bounding box
        x, y, w, h = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        side = int(max(w, h) * (1.0 + 2.0 * margin))
        cx, cy = x + w // 2, y + h // 2
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        x2 = min(w_img, x1 + side)
        y2 = min(h_img, y1 + side)
        # Re-adjust origin if clipped against right/bottom edge
        x1 = max(0, x2 - side)
        y1 = max(0, y2 - side)

        crop_area = (x2 - x1) * (y2 - y1)
        if crop_area >= 0.75 * (w_img * h_img):
            return None, face_count
        return (int(x1), int(y1), int(x2), int(y2)), face_count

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
                    if "calibration" in cfg:
                        self.temperature = float(cfg["calibration"].get("temperature", DEFAULT_TEMPERATURE))
                    if "model_version" in cfg:
                        self.model_version = str(cfg["model_version"])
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
        4. Crops to padded primary face ROI if portrait/wide shot (matches MTCNN training)
        5. Resizes to (224, 224) using high-quality Lanczos resampling
        6. Scales pixels via MobileNetV2 preprocess_input to [-1.0, 1.0]

        Returns:
            (preprocessed_batch_tensor, metadata_dict)
        """
        # 1. EXIF orientation correction first so metadata & coordinates match displayed orientation
        orig_format = pil_image.format or "JPEG"
        orig_mode = pil_image.mode
        has_exif = bool(pil_image.getexif())
        try:
            pil_image = ImageOps.exif_transpose(pil_image)
        except Exception:
            pass  # Fall back to original if EXIF is malformed

        metadata = {
            "format": orig_format,
            "dimensions": [pil_image.width, pil_image.height],
            "mode": orig_mode,
            "has_exif": has_exif,
            "face_roi": None,
            "face_count": 0,
            "blur_score": None,
        }

        # 2. Convert to RGB
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")

        # Measure image sharpness (Laplacian variance) for low-quality check
        if cv2 is not None:
            gray_q = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2GRAY)
            metadata["blur_score"] = round(float(cv2.Laplacian(gray_q, cv2.CV_64F).var()), 2)

        # 3. Detect & crop padded face ROI when image is wider/full-body than training crops
        roi, face_count = self._detect_face_roi(pil_image)
        metadata["face_count"] = face_count
        if roi is not None:
            metadata["face_roi"] = list(roi)
            target_img = pil_image.crop(roi)
        else:
            target_img = pil_image

        # 4. Resize to MobileNetV2 input dimensions (canonical bilinear matches v2 training/eval)
        resized = target_img.resize(self.target_size, Image.Resampling.BILINEAR)

        # 5. Convert to float numpy array [0, 255]
        img_array = np.array(resized, dtype=np.float32)

        # 6. Expand batch dimension: (224, 224, 3) -> (1, 224, 224, 3)
        img_batch = np.expand_dims(img_array, axis=0)

        # 7. Apply identical scaling as training: pixels mapped to [-1.0, 1.0]
        preprocessed = preprocess_input(img_batch)

        return preprocessed, metadata

    def predict(self, image_input: Image.Image | bytes | io.BytesIO) -> Dict[str, Any]:
        """Runs inference on a single image with horizontal-flip Test-Time Augmentation (TTA)."""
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

        # Test-Time Augmentation: batch original + horizontally flipped crop in one pass
        flipped_tensor = tensor[:, :, ::-1, :]
        tta_batch = np.concatenate([tensor, flipped_tensor], axis=0)
        raw_preds = self.model.predict(tta_batch, verbose=0)
        raw_score = float(np.mean(raw_preds[:, 0]))
        calibrated_score = _apply_temperature_scaling(raw_score, self.temperature)

        # Three-tier classification on calibrated probability (honest confidence = max(p, 1-p))
        if calibrated_score < self.threshold_low:
            prediction = "REAL"
            prediction_label = DISPLAY_LABELS["REAL"]
            confidence = round(1.0 - calibrated_score, 4)
        elif calibrated_score > self.threshold_high:
            prediction = "FAKE"
            prediction_label = DISPLAY_LABELS["FAKE"]
            confidence = round(calibrated_score, 4)
        else:
            prediction = "UNCERTAIN"
            prediction_label = DISPLAY_LABELS["UNCERTAIN"]
            # Honest max-class probability (e.g. 0.50 => 50%, NOT 100%)
            confidence = round(max(calibrated_score, 1.0 - calibrated_score), 4)

        # Input eligibility / reliability assessment
        w_img, h_img = metadata["dimensions"]
        face_count = metadata.get("face_count", 0)
        blur_score = metadata.get("blur_score")
        if min(w_img, h_img) < 96 or (blur_score is not None and blur_score < 15.0):
            reliability_status = "LOW_QUALITY"
            reliability_reason = "Image resolution or sharpness is too low for reliable face-swap analysis."
        elif face_count == 0 and min(w_img, h_img) > 350:
            reliability_status = "OUT_OF_SCOPE"
            reliability_reason = (
                "No clear frontal face detected in this image. A missing face is NOT evidence of authenticity."
            )
        elif face_count >= 2:
            reliability_status = "OUT_OF_SCOPE"
            reliability_reason = (
                f"Multiple faces ({face_count}) detected. Only the largest face crop was analyzed; results may be ambiguous."
            )
        elif prediction == "UNCERTAIN":
            reliability_status = "UNCERTAIN"
            reliability_reason = "Calibrated score falls inside the inconclusive band [0.35, 0.65]."
        else:
            reliability_status = "SUPPORTED"
            reliability_reason = "Single face analyzed within face-swap detector scope. Estimate only, not proof."

        return {
            "prediction": prediction,
            "prediction_label": prediction_label,
            "confidence": confidence,
            "raw_score": round(raw_score, 4),
            "calibrated_score": round(calibrated_score, 4),
            "model_version": self.model_version,
            "temperature": self.temperature,
            "reliability_status": reliability_status,
            "reliability_reason": reliability_reason,
            "face_count": face_count,
            "metadata": metadata,
            "scope_disclaimer": (
                "This detector estimates facial face-swap patterns learned from training data. "
                "It is NOT definitive proof of authenticity. 'NO SUPPORTED MANIPULATION DETECTED' "
                "does not verify an image is genuine. Fully AI-generated image detection and general "
                "photo tampering (splicing/copy-move/inpainting) are unsupported (Future Work)."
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

        tensor, metadata = self.preprocess_image(display_image)
        face_roi = metadata.get("face_roi")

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
                inputs=base_model.input,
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

            # Place heatmap onto full-resolution black canvas matching display_image
            # so screen-blend overlays in GradCamViewer align pixel-for-pixel with face_roi
            if face_roi is not None:
                x1, y1, x2, y2 = face_roi
                roi_heatmap = Image.fromarray(colored_uint8).resize(
                    (max(1, x2 - x1), max(1, y2 - y1)), Image.Resampling.BILINEAR
                )
                canvas = Image.new("RGB", (display_image.width, display_image.height), (0, 0, 0))
                canvas.paste(roi_heatmap, (x1, y1))
                return np.array(canvas)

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

"""
model.py — MobileNetV2 Transfer Learning Architecture for ImageGuard.

This module defines the neural network architecture:
1. Base: MobileNetV2 pre-trained on ImageNet (weights frozen).
2. Head: GlobalAveragePooling2D -> Dropout(0.5) -> Dense(1, sigmoid).

LABEL CONVENTION:
- Class 0: REAL
- Class 1: FAKE
Sigmoid output represents P(FAKE). Close to 1.0 = AI-generated; close to 0.0 = Real photo.
"""

from typing import Tuple
import os
from pathlib import Path

# Ensure KERAS_HOME points to local project workspace cache if not set
if "KERAS_HOME" not in os.environ:
    _local_keras = Path(__file__).resolve().parent.parent.parent / ".keras"
    if _local_keras.is_dir():
        os.environ["KERAS_HOME"] = str(_local_keras)

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2


def build_model(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    dropout_rate: float = 0.5,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Builds and compiles the ImageGuard transfer-learning classifier.

    Args:
        input_shape: (height, width, channels) of input images. Default: (224, 224, 3).
        dropout_rate: Dropout fraction in custom classification head. Default: 0.5.
        learning_rate: Initial Adam learning rate for head training. Default: 1e-3.

    Returns:
        Compiled tf.keras.Model ready for training or inference.
    """
    # 1. Base Feature Extractor (ImageNet weights, top removed)
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )

    # Freeze base feature extractor to preserve ImageNet visual representations
    base_model.trainable = False

    # 2. Custom Classification Head
    inputs = layers.Input(shape=input_shape, name="input_image")

    # Pass inputs through frozen base in inference mode (keeps batchnorm statistics frozen)
    x = base_model(inputs, training=False)

    # Spatial average pooling: turns (7, 7, 1280) feature map into (1280,) vector
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)

    # Regularization to mitigate overfitting
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)

    # Single output neuron with sigmoid activation for binary classification
    outputs = layers.Dense(1, activation="sigmoid", name="prediction_sigmoid")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="ImageGuard_MobileNetV2")

    # 3. Compilation
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    loss = tf.keras.losses.BinaryCrossentropy()
    metrics = [
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
    ]

    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    return model


def unfreeze_for_finetuning(
    model: tf.keras.Model,
    unfreeze_layers: int = 20,
    finetune_learning_rate: float = 1e-5,
) -> tf.keras.Model:
    """Optional Stage 2: Unfreezes the top N layers of the MobileNetV2 base
    for fine-tuning with a very small learning rate.

    Args:
        model: Model previously trained with frozen base.
        unfreeze_layers: Number of top layers to unfreeze.
        finetune_learning_rate: Low learning rate to avoid wrecking pre-trained weights.

    Returns:
        Re-compiled model ready for fine-tuning.
    """
    # Find the base_model layer
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) or "mobilenetv2" in layer.name.lower():
            base_model = layer
            break

    if base_model is None:
        raise ValueError("Could not find MobileNetV2 base within model.")

    # Unfreeze the base model container
    base_model.trainable = True

    # Freeze all layers EXCEPT the top unfreeze_layers
    for layer in base_model.layers[:-unfreeze_layers]:
        layer.trainable = False
    for layer in base_model.layers[-unfreeze_layers:]:
        # Keep BatchNorm layers frozen to avoid destabilizing batch statistics
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=finetune_learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


if __name__ == "__main__":
    test_model = build_model()
    test_model.summary()
    print("\n[✓] Model successfully instantiated.")
    print(f"Total params: {test_model.count_params():,}")
    trainable_params = sum(w.shape.num_elements() for w in test_model.trainable_weights)
    print(f"Trainable params (Head only): {trainable_params:,}")

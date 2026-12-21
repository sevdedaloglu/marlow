"""Image: name the thing in a still photo.

Library: Keras Applications, running on TensorFlow.
Model: MobileNetV2, ImageNet weights.
One forward pass, 1,000 everyday object classes. No boxes, no training.
"""

import time
from pathlib import Path

import numpy as np
from keras.applications.mobilenet_v2 import MobileNetV2, decode_predictions, preprocess_input
from keras.utils import img_to_array, load_img

IMAGE = Path("samples/dog.jpg")


def main():
    if not IMAGE.exists():
        raise FileNotFoundError(IMAGE)
    started = time.perf_counter()
    model = MobileNetV2(weights="imagenet")
    load_s = time.perf_counter() - started
    image = load_img(IMAGE, target_size=(224, 224))
    batch = preprocess_input(np.expand_dims(img_to_array(image), axis=0))
    t0 = time.perf_counter()
    probabilities = model.predict(batch, verbose=0)
    elapsed = time.perf_counter() - t0
    print(f"Loaded MobileNetV2 in {load_s:.1f}s")
    print(f"Image {IMAGE}")
    print(f"Forward pass {elapsed * 1000:.0f} ms")
    for rank, (imagenet_id, label, score) in enumerate(decode_predictions(probabilities, top=5)[0], start=1):
        print(f"  {rank}. {label:20s} {score:.2%}  ({imagenet_id})")


if __name__ == "__main__":
    main()

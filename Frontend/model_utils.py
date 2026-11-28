"""Model loading and prediction helpers for FruitWise.

If models/model1_final.keras and models/model2_final.keras exist, the real
models are used. Otherwise DummyModels is used so the app can be built and
tested before the trained models arrive.

!! CONFIRM THESE WITH MAHEEN'S HANDOFF NOTE BEFORE USING REAL MODELS !!
  - FRUIT_CLASSES: must be in the same order the model was trained with.
    Keras image_dataset_from_directory sorts folder names alphabetically,
    which gives the order below. If Maheen saved a class-names file, use that.
  - RAW_LABEL_ROTTEN: the dataset integer that means "rotten". The dataset
    page shows 0 = fresh, so a sigmoid output is P(rotten) when rotten = 1.
  - Preprocessing must match common.py: direct resize to 224x224, then
    mobilenet_v2.preprocess_input. Replace to_model_input() with an import
    from common.py if she provides one.
"""
import hashlib
import os

import numpy as np
from PIL import Image, ImageOps

from decision import FRESH, ROTTEN

IMG_SIZE = (224, 224)
FRUIT_CLASSES = ["apple", "banana", "grape", "guava",
                 "jujube", "orange", "pomegranate", "strawberry"]
RAW_LABEL_ROTTEN = 1          # 1 = rotten, 0 = fresh (check the handoff note)
ROTTEN_THRESHOLD = 0.5

MODEL1_PATH = os.path.join("models", "model1_final.keras")
MODEL2_PATH = os.path.join("models", "model2_final.keras")


def load_image(file_like):
    """Open an uploaded file as an upright RGB PIL image."""
    img = Image.open(file_like)
    img = ImageOps.exif_transpose(img)      # fix phone-photo rotation
    return img.convert("RGB")


def to_model_input(pil_img):
    """Direct resize to 224x224, then MobileNetV2 preprocessing. Shape (1,224,224,3)."""
    arr = np.asarray(pil_img.resize(IMG_SIZE), dtype="float32")
    try:
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        arr = preprocess_input(arr)
    except ImportError:
        arr = arr / 127.5 - 1.0             # same formula MobileNetV2 uses
    return arr[None, ...]


class DummyModels:
    """Stand-in predictions (deterministic per image). NOT real results."""
    is_dummy = True

    @staticmethod
    def _seed(img):
        small = np.asarray(img.resize((16, 16)), dtype="uint8").tobytes()
        return int(hashlib.md5(small).hexdigest(), 16)

    def predict_fruit(self, img):
        s = self._seed(img)
        return FRUIT_CLASSES[s % len(FRUIT_CLASSES)], 0.50 + (s % 50) / 100

    def predict_freshness(self, img):
        s = self._seed(img)
        label = ROTTEN if (s // 7) % 2 else FRESH
        return label, 0.50 + (s % 49) / 100


class RealModels:
    is_dummy = False

    def __init__(self, path1=MODEL1_PATH, path2=MODEL2_PATH):
        from tensorflow import keras
        self.m1 = keras.models.load_model(path1)
        self.m2 = keras.models.load_model(path2)

    def predict_fruit(self, img):
        probs = self.m1.predict(to_model_input(img), verbose=0)[0]
        idx = int(np.argmax(probs))
        return FRUIT_CLASSES[idx], float(probs[idx])

    def predict_freshness(self, img):
        p = float(self.m2.predict(to_model_input(img), verbose=0)[0][0])
        p_rotten = p if RAW_LABEL_ROTTEN == 1 else 1.0 - p
        if p_rotten >= ROTTEN_THRESHOLD:
            return ROTTEN, p_rotten
        return FRESH, 1.0 - p_rotten


def load_models():
    """Return the real models if both files exist, otherwise dummy models."""
    if os.path.exists(MODEL1_PATH) and os.path.exists(MODEL2_PATH):
        return RealModels()
    return DummyModels()

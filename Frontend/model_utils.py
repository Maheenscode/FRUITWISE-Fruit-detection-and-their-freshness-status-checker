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
DEFAULT_FRUIT_CLASSES = ["apple", "banana", "grape", "guava",
                         "jujube", "orange", "pomegranate", "strawberry"]
RAW_LABEL_ROTTEN = 1          # Maheen's note: fresh = 0, rotten = 1
ROTTEN_THRESHOLD = 0.5        # Maheen's note: P(rotten) >= 0.5 means Rotten

MODEL1_PATH = os.path.join("models", "model1_final.keras")
MODEL2_PATH = os.path.join("models", "model2_final.keras")
CLASS_NAMES_PATH = os.path.join("models", "class_names.json")


def load_fruit_classes(path=CLASS_NAMES_PATH):
    """Read the fruit class order from class_names.json if it exists.

    Accepts a plain list, a dict {"0": "apple", ...}, or a dict that holds the
    fruit list under a key containing "fruit" or "model1". Falls back to the
    alphabetical default otherwise.
    """
    import json
    if not os.path.exists(path):
        return list(DEFAULT_FRUIT_CLASSES)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, list) and ("fruit" in k.lower() or "model1" in k.lower()):
                    data = v
                    break
            else:
                if all(str(k).isdigit() for k in data):
                    data = [data[k] for k in sorted(data, key=int)]
        if isinstance(data, list) and data and all(isinstance(x, str) for x in data):
            return data
    except Exception:
        pass
    print("WARNING: could not read class_names.json, using the default fruit order.")
    return list(DEFAULT_FRUIT_CLASSES)


FRUIT_CLASSES = load_fruit_classes()


def load_image(file_like):
    """Open an uploaded file as an upright RGB PIL image."""
    img = Image.open(file_like)
    img = ImageOps.exif_transpose(img)      # fix phone-photo rotation
    return img.convert("RGB")


def to_model_input(pil_img):
    """Direct resize to 224x224, then MobileNetV2 preprocessing. Shape (1,224,224,3)."""
    rgb = np.asarray(pil_img.convert("RGB"), dtype="uint8")
    try:
        import common                        # Maheen's shared preprocessing
        return np.expand_dims(np.asarray(common.preprocess_image(rgb)), 0)
    except ImportError:
        # Only used when TensorFlow / common.py are missing (dummy mode).
        arr = np.asarray(pil_img.resize(IMG_SIZE), dtype="float32")
        return (arr / 127.5 - 1.0)[None, ...]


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

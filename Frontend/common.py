# common.py - shared settings and preprocessing for FruitWise.
# Used by training AND by the Streamlit app, so both preprocess images identically.

import tensorflow as tf

IMG_SIZE = 224  # MobileNetV2 expects 224x224 images

FRUIT_CLASSES = ["apple", "banana", "grape", "guava", "jujube", "orange", "pomegranate", "strawberry"]
FRESHNESS_CLASSES = ["fresh", "rotten"]


def preprocess_image(image):
    """Prepare one image for MobileNetV2.
    image: a tensor/array of shape (height, width, 3), RGB, any size.
    Returns a float32 tensor of shape (224, 224, 3).
    """
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))  # direct resize (no cropping)
    image = tf.cast(image, tf.float32)
    return tf.keras.applications.mobilenet_v2.preprocess_input(image)  # scales pixels to [-1, 1]
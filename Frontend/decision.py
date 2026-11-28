"""Decision logic for FruitWise.

Rules (from the proposal):
  1. The user submits 2 or 3 images of the same fruit.
  2. Model 1 predicts the fruit type for every image. All predictions must agree.
     If they do not, the user is asked to retake the images and Model 2 is NOT run.
  3. Otherwise Model 2 predicts Fresh/Rotten for every image.
     The final result is Rotten if at least one image is Rotten,
     and Fresh only if every image is Fresh.

The models are passed in as functions so this file can be tested with fake
predictions, without TensorFlow or real images.
"""

FRESH = "Fresh"
ROTTEN = "Rotten"
MIN_IMAGES = 2
MAX_IMAGES = 3


def check_image_count(n):
    """True if the number of submitted images is allowed (2 or 3)."""
    return MIN_IMAGES <= n <= MAX_IMAGES


def check_fruit_consistency(fruit_labels):
    """Return (True, fruit) if every label is the same, else (False, None)."""
    if not fruit_labels:
        return False, None
    first = fruit_labels[0]
    if all(label == first for label in fruit_labels):
        return True, first
    return False, None


def combine_freshness(freshness_labels):
    """Rotten if any image is Rotten, otherwise Fresh."""
    if not freshness_labels:
        raise ValueError("No freshness predictions to combine.")
    for label in freshness_labels:
        if label not in (FRESH, ROTTEN):
            raise ValueError(f"Unknown freshness label: {label!r}")
    return ROTTEN if any(label == ROTTEN for label in freshness_labels) else FRESH


def run_workflow(images, predict_fruit, predict_freshness):
    """Run the full multi-image workflow.

    predict_fruit(image)      -> (fruit_label, confidence)
    predict_freshness(image)  -> ("Fresh" or "Rotten", confidence)

    Returns a dict with:
      status             "ok", "retake" or "invalid_count"
      fruit              agreed fruit type (only when status == "ok")
      final              "Fresh" or "Rotten" (only when status == "ok")
      fruit_results      per-image (label, confidence) from Model 1
      freshness_results  per-image (label, confidence) from Model 2, or None
      message            text to show the user
    """
    n = len(images)
    if not check_image_count(n):
        return {
            "status": "invalid_count",
            "fruit": None,
            "final": None,
            "fruit_results": None,
            "freshness_results": None,
            "message": f"Please upload {MIN_IMAGES} or {MAX_IMAGES} images "
                       f"of the same fruit (you uploaded {n}).",
        }

    fruit_results = [predict_fruit(img) for img in images]
    consistent, fruit = check_fruit_consistency([r[0] for r in fruit_results])

    if not consistent:
        return {
            "status": "retake",
            "fruit": None,
            "final": None,
            "fruit_results": fruit_results,
            "freshness_results": None,
            "message": "The images were recognised as different fruit types. "
                       "Please check or retake the images so they all show "
                       "the same fruit.",
        }

    freshness_results = [predict_freshness(img) for img in images]
    final = combine_freshness([r[0] for r in freshness_results])

    return {
        "status": "ok",
        "fruit": fruit,
        "final": final,
        "fruit_results": fruit_results,
        "freshness_results": freshness_results,
        "message": f"{fruit.capitalize()}: {final}",
    }

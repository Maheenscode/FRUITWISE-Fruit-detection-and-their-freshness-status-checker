"# FRUITWISE-Fruit-detection-and-their-freshness-status-checker" 
#expected folder structure
FruitWise/
  common.py                      shared preprocessing (used by training and the app)
  raw/                           the 3,200 Hugging Face images, one copy each
    apple/fresh/  apple/rotten/
    ... (8 fruits)
  data/
    manifest.csv                 every image, its split, and its source
    model1_fruit/                fruit-type model (8 classes)
      train/<fruit>/   val/<fruit>/   test_hf/<fruit>/
    model2_freshness/            freshness model (2 classes)
      train/fresh/  train/rotten/  val/...  test_hf/...
  own_photos/                    your supermarket photos (external test only)
    raw/<fruit>/<fresh|rotten>/  your 197 photos, as they are now
    clean/                       later: cleaned, resized, renamed copies (Chunk 8)
    ambiguous/                   later: unclear photos, excluded from testing
    metadata.csv                 later: one row per photo (Chunk 7 and 8)
    own_predictions.csv          later: model predictions on your photos (Chunk 9)
  models/
    model1_baseline.keras        Chunk 3
    model2_baseline.keras        Chunk 4
    model1_final.keras           Chunk 5 (fine-tuned)
    model2_final.keras           Chunk 5 (fine-tuned)
    class_names.json             label order for both models (done)
  results/
    model1_baseline_history.csv  training history (Chunk 3)
    model1_baseline_curves.png   learning curves (Chunk 3)
    results_test_hf/             test metrics, confusion matrices, examples (Chunk 6)
  notebooks/                     your Colab notebooks, saved here

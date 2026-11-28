from tensorflow import keras
for p in ("models/model1_final.keras", "models/model2_final.keras"):
    m = keras.models.load_model(p)
    print(p, m.input_shape, m.output_shape)
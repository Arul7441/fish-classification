import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = (224, 224)

val_gen = ImageDataGenerator(rescale=1./255)

val_data = val_gen.flow_from_directory(
    "data/val",
    target_size=IMG_SIZE,
    batch_size=32,
    class_mode='categorical'
)

models = ["cnn", "mobilenet"]

for m in models:
    model = tf.keras.models.load_model(f"models/{m}.h5")
    loss, acc = model.evaluate(val_data)
    print(f"{m} Accuracy: {acc:.2f}")

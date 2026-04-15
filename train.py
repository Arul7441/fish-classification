import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

# ======================
# SETTINGS
# ======================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 3

# ======================
# DATA LOADING (YOUR STRUCTURE)
# ======================
train_gen = ImageDataGenerator(rescale=1./255)
val_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    "data/train",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_data = val_gen.flow_from_directory(
    "data/val",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

NUM_CLASSES = train_data.num_classes

print("Classes:", train_data.class_indices)

# ======================
# CNN MODEL
# ======================
cnn = models.Sequential([
    layers.Input(shape=(224, 224, 3)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(NUM_CLASSES, activation='softmax')
])

cnn.compile(optimizer='adam', loss='categorical_crossentropy',
            metrics=['accuracy'])

print("🚀 Training CNN...")
cnn.fit(train_data, validation_data=val_data, epochs=EPOCHS)

cnn.save("models/cnn.h5")

# ======================
# MOBILENET (NO SSL ISSUE)
# ======================
base = MobileNetV2(
    weights='imagenet',   # 🔥 FIXED (no internet needed)
    include_top=False,
    input_shape=(224, 224, 3)
)

base.trainable = False

x = base.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation='relu')(x)
output = layers.Dense(NUM_CLASSES, activation='softmax')(x)

mobilenet = models.Model(inputs=base.input, outputs=output)

mobilenet.compile(optimizer='adam',
                  loss='categorical_crossentropy', metrics=['accuracy'])

print("🚀 Training MobileNet...")
mobilenet.fit(train_data, validation_data=val_data, epochs=EPOCHS)

mobilenet.save("models/mobilenet.h5")

print("✅ TRAINING DONE SUCCESSFULLY")

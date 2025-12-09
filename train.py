import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model import build_model
import os

# Configuration
BATCH_SIZE = 64
EPOCHS = 25
IMG_SIZE = (48, 48)
TRAIN_DIR = '../datasets/fer2013/train' # Update this path
VAL_DIR = '../datasets/fer2013/test'    # Update this path
MODEL_PATH = '../models/emotion_model.h5'

def train():
    if not os.path.exists(TRAIN_DIR):
        print(f"Error: Dataset not found at {TRAIN_DIR}. Please download FER-2013 or similar.")
        return

    # Data Generators
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    val_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        color_mode='grayscale',
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )

    val_generator = val_datagen.flow_from_directory(
        VAL_DIR,
        target_size=IMG_SIZE,
        color_mode='grayscale',
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    # Build and Train
    model = build_model(num_classes=7)
    
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )

    print("Starting training...")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator,
        callbacks=[checkpoint, early_stop]
    )
    
    print(f"Training complete. Best model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()

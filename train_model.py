# Import necessary libraries

import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from train_cnn import build_cnn_model

# Paths
# Set up data generators for training and validation datasets
# These help load and preprocess images in batches
# Define directories for training and validation datasets
# Ensure the model is saved in a specific directory
base_dir = 'data'
train_dir = os.path.join(base_dir, 'train')
val_dir = os.path.join(base_dir, 'val')
model_save_path = 'model/fish_cnn.h5'

# Data generators
# Create an instance of ImageDataGenerator for data augmentation
datagen = ImageDataGenerator(rescale=1./255)

# Build a simple CNN model for image classification
# Create training and validation data generators
train_gen = datagen.flow_from_directory(
    train_dir,
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical'
)

# Create validation data generator
# This will be used to evaluate the model during training
val_gen = datagen.flow_from_directory(
    val_dir,
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical'
)

# Model
model = build_cnn_model(input_shape=(128, 128, 3), num_classes=len(train_gen.class_indices))

# Training
model.fit(train_gen, validation_data=val_gen, epochs=10)

# Save model
os.makedirs('model', exist_ok=True)
model.save(model_save_path)
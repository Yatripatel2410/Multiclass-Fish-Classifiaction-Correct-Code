# This code is part of a utility module that provides functions to load a pre-trained CNN model and preprocess images for prediction.
# It includes necessary imports and defines functions for loading the model and preprocessing images.
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Function to load a pre-trained CNN model
# This function loads the model from a specified path and returns it.
# It assumes the model is saved in 'model/fish_cnn.h5'.
# The model is ready for making predictions on new images.
def load_trained_model(model_path='model/fish_cnn.h5'):
    return load_model(model_path)

# Function to preprocess an image for prediction
# This function takes an image path, loads the image, resizes it to the target size,
# converts it to an array, expands its dimensions, and normalizes the pixel values.
# It returns the preprocessed image ready for input into the CNN model.
def preprocess_image(img_path, target_size=(128, 128)):
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    return img_array
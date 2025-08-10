# NAME: PATEL YATRI AMULKUMAR
# PROJECT NSME: Multiclass Fish Image Classification

'''
Problem Statement:
This project focuses on classifying fish images into multiple categories using deep learning models. The task involves training a CNN from scratch and leveraging transfer learning with pre-trained models to enhance performance. The project also includes saving models for later use and deploying a Streamlit application to predict fish categories from user-uploaded images.

'''

# This code is part of a Flask application that predicts fish species from images.
# It uses a pre-trained CNN model and processes uploaded images for prediction.
# It includes necessary imports, model loading, image preprocessing, and a prediction endpoint.
from flask import Flask, request, jsonify
from utils import load_trained_model, preprocess_image
import numpy as np
import os

# Load the pre-trained model
# This assumes the model is saved in 'model/fish_cnn.h5'
# Initialize Flask app
# The model is loaded from the specified path and is ready for predictions.
# The class names are predefined for the fish species.
app = Flask(__name__)
model = load_trained_model()
class_names = ['animal fish', 'aquatic fish', 'marine fish', 'freshwater fish', 'tropical fish']

# Define a route for prediction
# This route accepts POST requests with an image file.
# It processes the image, makes a prediction using the loaded model, and returns the predicted class.
# If no image is uploaded, it returns an error message.
# The image is saved temporarily to a directory before processing.
# The prediction result is returned as a JSON response.
# The endpoint is '/predict' and it expects an image file in the request.
# The prediction is made by preprocessing the image and using the model to predict the class.
@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    img = request.files['image']
    temp_dir = 'temp'
    os.makedirs(temp_dir, exist_ok=True)
    img_path = os.path.join(temp_dir, img.filename)
    img.save(img_path)

    processed_img = preprocess_image(img_path)
    prediction = model.predict(processed_img)
    predicted_class = class_names[np.argmax(prediction)]

    return jsonify({'predicted_class': predicted_class})

# Run the Flask app
# The app runs in debug mode, which is useful for development.
# It listens on the default port 5000.
# This allows the app to be accessed via http://localhost:5000/predict for predictions.
if __name__ == '__main__':
    app.run(debug=True)
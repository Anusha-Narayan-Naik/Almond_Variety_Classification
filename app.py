import os
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

app = Flask(__name__)

# Load your model
model = load_model('almond_variety_model.h5')


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    accuracy = None
    uploaded_filename = None

    if request.method == 'POST':
        # Get the uploaded image
        uploaded_file = request.files['image']

        if uploaded_file:
            # Save the uploaded image to a temporary location
            uploaded_filename = uploaded_file.filename
            img_path = os.path.join('static', uploaded_filename)
            uploaded_file.save(img_path)

            # Load the image for prediction
            img = image.load_img(img_path, target_size=(150, 150))  # Adjust size as needed
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize the image

            # Make a prediction
            preds = model.predict(img_array)
            class_labels = ['Ak', 'Nurlu', 'Sıra', 'Kapadokya']  # Update with your class names
            prediction_index = np.argmax(preds[0])
            prediction = class_labels[prediction_index]
            accuracy = round(np.max(preds[0]) * 100, 2)  # Calculate accuracy percentage

    return render_template('index.html', prediction=prediction, accuracy=accuracy, uploaded_filename=uploaded_filename)


if __name__ == '__main__':
    app.run(debug=True)
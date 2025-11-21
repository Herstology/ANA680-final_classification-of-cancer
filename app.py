from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import pickle
import io


#Load artifacts and model


#Load metadata we saved in cnn_model.pkl
with open("cnn_model.pkl", "rb") as f:
    artifacts = pickle.load(f)

INPUT_SHAPE = artifacts["input_shape"]      # (224, 224, 3)
CLASS_NAMES = artifacts["class_names"]     # ['colon_aca', 'colon_n', ...]
MODEL_FILE  = artifacts["model_file"]      # "cnn_model.keras"

#Load the trained Keras model
model = load_model(MODEL_FILE)


#Helper: preprocess image


def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Convert a PIL image to a NumPy array with the right shape
    for the CNN: (1, 224, 224, 3).

    Note: we do NOT divide by 255 here because the model's
    first layer is Rescaling(1./255), so it handles that.
    """
    image = image.convert("RGB")                 # ensure 3 channels
    image = image.resize((INPUT_SHAPE[0], INPUT_SHAPE[1]))
    img_array = np.array(image, dtype="float32")
    img_array = np.expand_dims(img_array, axis=0)  # add batch dimension
    return img_array


#Define the Flask app


app = Flask(__name__)

@app.route("/", methods=["GET"])
def home():
    """Simple health check route."""
    return jsonify({"message": "Lung/colon CNN API is running."})

@app.route("/predict", methods=["POST"])
def predict():
    """
    Expect a POST request with an image file in form field 'image'.
    Returns the predicted class and probabilities.
    """
    if "image" not in request.files:
        return jsonify({"error": "No file part 'image' in the request"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    # Read image file into PIL Image
    image_bytes = file.read()
    image = Image.open(io.BytesIO(image_bytes))

    # Preprocess and predict
    input_tensor = preprocess_image(image)
    preds = model.predict(input_tensor)

    # preds shape: (1, num_classes)
    probs = preds[0].tolist()
    predicted_index = int(np.argmax(preds[0]))
    predicted_class = CLASS_NAMES[predicted_index]

    return jsonify({
        "predicted_class": predicted_class,
        "predicted_index": predicted_index,
        "class_names": CLASS_NAMES,
        "probabilities": probs
    })


#Run the app (local only)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

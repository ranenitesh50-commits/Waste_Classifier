from flask import Flask, render_template, request, redirect, url_for
import tensorflow as tf
import numpy as np
import os
import json
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = tf.keras.models.load_model("model.h5")

with open("class_names.json", "r") as f:
    class_names = json.load(f)

disposal_guidelines = {
    "organic": {
        "method": "Compost",
        "steps": ["Separate food waste", "Use compost pit", "Avoid plastics"]
    },
    "recyclable": {
        "method": "Recycling Center",
        "steps": ["Clean items", "Sort materials", "Send to center"]
    },
    "hazardous": {
        "method": "Authorized Disposal",
        "steps": ["Do not mix", "Use government facility", "Handle carefully"]
    }
}

# temporary storage
result_data = {}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in {"png", "jpg", "jpeg"}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["file"]

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)


    img = image.load_img(filepath, target_size=(224, 224))
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    print("Class Names:", class_names)
    print("Prediction Values:", prediction)

    class_index = np.argmax(prediction)
    confidence = float(np.max(prediction)) * 100
    result = class_names[class_index]

    print("Predicted Class:", result)
    print("Confidence:", confidence)

    info = disposal_guidelines.get(result.lower(), {})

    # store temporarily
    result_data["data"] = {
    "result": result,
    "confidence": round(confidence, 2),
    "method": info.get("method", ""),
    "steps": info.get("steps", []),
    "img": f"uploads/{filename}"
}

    return redirect(url_for("result"))


@app.route("/result")
def result():
    return render_template("result.html", data=result_data.get("data"))


if __name__ == "__main__":
    app.run(debug=True)
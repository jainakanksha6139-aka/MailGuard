
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import csv
import os
from datetime import datetime

app = Flask(__name__)
CORS(app)

model = joblib.load("mailguard_text_model.pkl")

LOG_FILE = "prediction_history.csv"

# Create CSV file if it does not exist
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Date",
            "Prediction",
            "Confidence",
            "Email_Length"
        ])

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True) or {}
    email_text = data.get("email", "").strip()

    if not email_text:
        return jsonify({"error": "Please enter an email message"}), 400

    prediction = int(model.predict([email_text])[0])

    probabilities = model.predict_proba([email_text])[0]
    confidence = float(max(probabilities)) * 100

    result = "Spam" if prediction == 1 else "Ham"

    # Save prediction history without storing email content
    with open(LOG_FILE, "a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            result,
            round(confidence, 2),
            len(email_text)
        ])

    return jsonify({
        "prediction": "Spam" if prediction == 1 else "Not Spam",
        "confidence": round(confidence, 2)
    })

@app.route("/history")
def history():
    rows = []

    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as file:
            reader = csv.DictReader(file)
            rows = list(reader)

    return jsonify(rows)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)

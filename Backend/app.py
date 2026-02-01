from flask import Flask, jsonify , request
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

print("ML model loaded successfully!")

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Smart crop Advisory API is running!"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "No data received"}), 400

        location = data.get("location")
        season = data.get("season")

        # TEMP: Dummy values (later auto fetch)
        N = 59
        P = 50
        K = 43                             
        temperature = 24.0
        humidity = 77
        ph = 6.6
        rainfall = 175.0

        # Prepare input for ML
        features = np.array([
            [N, P, K, temperature, humidity, ph, rainfall]
        ])

        # Predict
        prediction = model.predict(features)[0]

        result = {
            "location": location,
            "season": season,
            "recommended_crop": prediction
        }

        return jsonify(result)

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"error": "Server failed"}), 500

    
if __name__ == "__main__":
    print("Starting Smart Crop Advisory Server...")
    app.run(host="0.0.0.0", port=5000, debug=True)
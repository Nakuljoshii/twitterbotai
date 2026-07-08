from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)
CORS(app)

# Load model and feature order
model = joblib.load("model/twitter_bot_detector.pkl")
features = joblib.load("model/features.pkl")


@app.route("/")
def home():
    return "Twitter Bot AI Running"


@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    print("\n" + "=" * 80)
    print("RAW DATA RECEIVED")
    print("=" * 80)
    print(data)

    # Create dataframe
    df = pd.DataFrame([data])

    print("\nRAW DATAFRAME")
    print("=" * 80)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    print(df)

    # Apply SAME preprocessing used during training
    df["followers"] = np.log1p(df["followers"])
    df["following"] = np.log1p(df["following"])
    df["tweets"] = np.log1p(df["tweets"])
    df["followers_following_ratio"] = np.log1p(
        df["followers_following_ratio"]
    )

    print("\nAFTER LOG TRANSFORM")
    print("=" * 80)
    print(df)

    # Reorder exactly as model expects
    df = df[features]

    print("\nFEATURE ORDER")
    print("=" * 80)
    print(features)

    print("\nFEATURES SENT TO MODEL")
    print("=" * 80)
    print(df)

    print("\nFEATURE VALUES")
    print("=" * 80)
    for col in df.columns:
        print(f"{col:35}: {df.iloc[0][col]}")

    # Prediction
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0]

    print("\nMODEL OUTPUT")
    print("=" * 80)
    print(f"Prediction          : {prediction}")
    print(f"Human Probability   : {probability[0]:.6f}")
    print(f"Bot Probability     : {probability[1]:.6f}")

    print("=" * 80 + "\n")

    return jsonify({
        "prediction": int(prediction),
        "bot_probability": round(float(probability[1]), 4),
        "human_probability": round(float(probability[0]), 4)
    })


if __name__ == "__main__":
    app.run(port=5000, debug=True)
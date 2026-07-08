import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("Loading ML dataset...")

df = pd.read_csv("datasets/ml_dataset.csv")

X = df.drop(columns=["label"])
y = df["label"]

print("\nTraining Features:")
print(X.columns.tolist())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining model...")

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, pred))
print("\nClassification Report\n")
print(classification_report(y_test, pred))

joblib.dump(model, "model/twitter_bot_detector.pkl")
joblib.dump(list(X.columns), "model/features.pkl")

print("\n===================================")
print("Training Complete!")
print("Model saved.")
print("Features saved.")
print("===================================")
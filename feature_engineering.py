import pandas as pd
import numpy as np

print("Loading dataset...")

df = pd.read_csv("datasets/training_dataset.csv")

features = pd.DataFrame()

# ==========================
# Numeric Features (Log Scaled)
# ==========================

followers = df["followers_count"].fillna(0)
following = df["friends_count"].fillna(0)
tweets = df["statuses_count"].fillna(0)

features["followers"] = np.log1p(followers)
features["following"] = np.log1p(following)
features["tweets"] = np.log1p(tweets)

ratio = followers / (following + 1)

features["followers_following_ratio"] = np.log1p(ratio)

# ==========================
# Username Features
# ==========================

features["username_length"] = (
    df["screen_name"]
    .fillna("")
    .astype(str)
    .str.len()
)

features["digit_count"] = (
    df["screen_name"]
    .fillna("")
    .astype(str)
    .str.count(r"\d")
)

# ==========================
# Bio Features
# ==========================

features["bio_length"] = (
    df["description"]
    .fillna("")
    .astype(str)
    .str.len()
)

features["has_bio"] = (
    df["description"]
    .fillna("")
    .astype(str)
    .str.len() > 0
).astype(int)

# ==========================
# Website
# ==========================

features["has_website"] = (
    df["url"]
    .fillna("")
    .astype(str)
    .str.len() > 0
).astype(int)

# ==========================
# Banner
# ==========================

features["has_banner"] = (
    df["profile_banner_url"]
    .fillna("")
    .astype(str)
    .str.len() > 0
).astype(int)

# ==========================
# Location
# ==========================

features["has_location"] = (
    df["location"]
    .fillna("")
    .astype(str)
    .str.len() > 0
).astype(int)

# ==========================
# Label
# ==========================

features["label"] = df["label"]

features.to_csv("datasets/ml_dataset.csv", index=False)

print("\nFirst 5 rows:")
print(features.head())

print("\nDataset Statistics:")
print(features.describe())

print("\nSaved datasets/ml_dataset.csv")
print("Shape:", features.shape)
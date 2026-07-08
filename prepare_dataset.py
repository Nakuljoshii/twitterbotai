import pandas as pd

genuine = pd.read_csv("datasets/genuine_users.csv")
bots = pd.read_csv("datasets/spambots_users.csv")

genuine["label"] = 0
bots["label"] = 1

data = pd.concat([genuine, bots], ignore_index=True)

data.to_csv("datasets/training_dataset.csv", index=False)

print(data.shape)
print(data["label"].value_counts())
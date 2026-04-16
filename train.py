import pandas as pd
import numpy as np
import os
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

print("Chargement des données...")
dfs = []
for fichier in os.listdir("data"):
    if fichier.endswith(".csv"):
        df = pd.read_csv(f"data/{fichier}")
        dfs.append(df)

dataset = pd.concat(dfs, ignore_index=True)
print(f"Total échantillons : {len(dataset)}")
print(f"Signes détectés : {dataset['label'].unique()}")

X = dataset.drop("label", axis=1).values
y = dataset["label"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nEntraînement du modèle...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"\nPrécision du modèle : {accuracy * 100:.1f}%")
print("\nRapport détaillé :")
print(classification_report(y_test, predictions))

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\nModèle sauvegardé dans model.pkl")
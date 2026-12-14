import random
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

random.seed(42)
np.random.seed(42)

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

models = {
    "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

rows = []
for name, model in models.items():
    model.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, model.predict(X_te))
    rows.append({"model": name, "test_accuracy": acc})

df = pd.DataFrame(rows)
df.to_csv("lab01/results/baseline_accuracy.csv", index=False, float_format="%.4f")
print(f"train={len(X_tr)} test={len(X_te)}")
print(df)
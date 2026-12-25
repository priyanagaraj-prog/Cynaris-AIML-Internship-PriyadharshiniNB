from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, average_precision_score
from imblearn.over_sampling import SMOTE
from collections import Counter

def main():
    X, y = make_classification(n_samples=1200, n_features=12, n_informative=6,
                               n_redundant=2, weights=[0.93, 0.07],
                               random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.2, random_state=42, stratify=y
    )
    print("Original train class counts:", Counter(y_train))
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    baseline = LogisticRegression(max_iter=1000, random_state=42)
    baseline.fit(X_train_s, y_train)
    baseline_prob = baseline.predict_proba(X_test_s)[:, 1]
    print("Baseline average precision:", round(average_precision_score(y_test, baseline_prob), 4))

    # Resample training data only. Never apply SMOTE before the split.
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train_s, y_train)
    print("After SMOTE:", Counter(y_res))
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_res, y_res)
    pred = model.predict(X_test_s)
    prob = model.predict_proba(X_test_s)[:, 1]
    print("SMOTE average precision:", round(average_precision_score(y_test, prob), 4))
    print(classification_report(y_test, pred, zero_division=0))

    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    pd.DataFrame({"actual": y_test, "predicted": pred, "positive_probability": prob}).to_csv(out / "smote_predictions.csv", index=False)

if __name__ == "__main__":
    main()

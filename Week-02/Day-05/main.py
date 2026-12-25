from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

def main():
    rng = np.random.default_rng(42)
    n = 500
    df = pd.DataFrame({
        "age": rng.integers(22, 60, n).astype(float),
        "experience": rng.integers(0, 30, n).astype(float),
        "salary": rng.normal(60000, 20000, n),
        "department": rng.choice(["Engineering", "Sales", "HR", "Marketing"], n),
        "education": rng.choice(["Bachelor", "Master", "PhD", "Diploma"], n),
    })
    # A deterministic target with signal from available features.
    logit = -2.0 + 0.05 * df["experience"] + 0.000015 * df["salary"] + (df["department"] == "Engineering") * 0.7
    probability = 1 / (1 + np.exp(-logit))
    df["attrition"] = (rng.random(n) < probability).astype(int)
    df.loc[rng.choice(n, 40, replace=False), "age"] = np.nan
    df.loc[rng.choice(n, 25, replace=False), "salary"] = np.nan

    X, y = df.drop(columns="attrition"), df["attrition"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    numeric = ["age", "experience", "salary"]
    categorical = ["department", "education"]
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    model = Pipeline([("preprocess", preprocessor), ("classifier", LogisticRegression(max_iter=1000))])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print("Input columns:", X_train.shape[1])
    print("Transformed feature count:", model.named_steps["preprocess"].transform(X_train).shape[1])
    print("Accuracy:", round(accuracy_score(y_test, pred), 4))
    print(classification_report(y_test, pred, zero_division=0))
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    pd.DataFrame({"actual": y_test, "predicted": pred}).to_csv(out / "pipeline_predictions.csv", index=False)

if __name__ == "__main__":
    main()

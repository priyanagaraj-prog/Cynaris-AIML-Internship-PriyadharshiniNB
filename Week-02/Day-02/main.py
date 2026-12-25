from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_regression

def main():
    rng = np.random.default_rng(42)
    n = 150
    X = pd.DataFrame({
        "age": rng.integers(18, 65, n),
        "income": rng.lognormal(10.5, 0.8, n),
        "study_hours": rng.uniform(0, 10, n),
        "attendance": rng.uniform(40, 100, n),
        "practice_tests": rng.integers(0, 12, n),
    })
    y = 2.5 * X["study_hours"] + 0.15 * X["attendance"] + 1.8 * X["practice_tests"] + rng.normal(0, 3, n)
    X.loc[[2, 9, 20], "income"] = X["income"].median()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)

    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    rows = []
    for name, scaler in [("StandardScaler", StandardScaler()), ("MinMaxScaler", MinMaxScaler()), ("RobustScaler", RobustScaler())]:
        train_scaled = scaler.fit_transform(X_train)
        test_scaled = scaler.transform(X_test)
        rows.append({"scaler": name, "train_mean": float(train_scaled.mean()), "train_std": float(train_scaled.std()),
                     "train_min": float(train_scaled.min()), "train_max": float(train_scaled.max()),
                     "test_rows": len(test_scaled)})
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.boxplot(train_scaled, tick_labels=X.columns)
        ax.set_title(f"{name}: training feature distributions")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(out / f"{name.lower()}.png")
        plt.close(fig)
    report = pd.DataFrame(rows)
    report.to_csv(out / "scaler_comparison.csv", index=False)
    print(report.to_string(index=False))

    selector = SelectKBest(score_func=f_regression, k=3).fit(X_train, y_train)
    scores = pd.DataFrame({"feature": X.columns, "score": selector.scores_, "selected": selector.get_support()})
    scores.to_csv(out / "top_features.csv", index=False)
    print("\\nTop features:\\n", scores.sort_values("score", ascending=False))
    print("All transforms were fitted on train data and only applied to test data.")

if __name__ == "__main__":
    main()

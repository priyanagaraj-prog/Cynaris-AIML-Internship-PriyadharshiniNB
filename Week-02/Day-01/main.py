from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif

def main():
    rng = np.random.default_rng(7)
    n = 120
    df = pd.DataFrame({
        "age": rng.integers(18, 30, n),
        "study_hours": rng.uniform(1, 8, n),
        "assignments": rng.integers(0, 10, n),
        "midterm": rng.integers(30, 100, n),
        "grade": rng.choice(["F", "C", "B", "A"], n, p=[.1, .2, .4, .3]),
        "department": rng.choice(["CSE", "ECE", "IT"], n),
    })
    y = (df["midterm"] + df["study_hours"] * 5 + df["assignments"] * 2 > 100).astype(int)
    print("LabelEncoder (grade):", LabelEncoder().fit_transform(df["grade"])[:10])
    onehot = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    print("OneHot shape:", onehot.fit_transform(df[["department"]]).shape)
    ordinal = OrdinalEncoder(categories=[["F", "C", "B", "A"]])
    print("Ordinal grade:", ordinal.fit_transform(df[["grade"]])[:10].ravel())

    X = df[["age", "study_hours", "assignments", "midterm"]]
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    scaled = {}
    for name, scaler in [("standard", StandardScaler()), ("minmax", MinMaxScaler()), ("robust", RobustScaler())]:
        values = scaler.fit_transform(X)
        scaled[name] = values
        plt.figure(figsize=(8, 4))
        plt.boxplot(values, tick_labels=X.columns)
        plt.title(f"{name.title()} scaled feature distributions")
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(out / f"{name}_scaling.png")
        plt.close()

    selector = SelectKBest(score_func=f_classif, k=3).fit(X, y)
    ranking = pd.DataFrame({"feature": X.columns, "f_score": selector.scores_, "selected": selector.get_support()})
    print("\\nFeature selection:\\n", ranking.sort_values("f_score", ascending=False))
    ranking.to_csv(out / "feature_scores.csv", index=False)
    print("Note: fit encoders/scalers/selectors on training data only in a real ML workflow.")

if __name__ == "__main__":
    main()

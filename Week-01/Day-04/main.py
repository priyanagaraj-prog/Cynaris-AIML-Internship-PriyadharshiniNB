from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    rng = np.random.default_rng(42)
    n = 200
    df = pd.DataFrame({
        "age": rng.integers(18, 60, n),
        "study_hours": rng.uniform(1, 8, n),
        "attendance": rng.uniform(55, 100, n),
        "score": rng.normal(70, 12, n).clip(0, 100),
        "department": rng.choice(["CSE", "ECE", "IT", "MECH"], n),
    })
    df.loc[[4, 19, 77], "score"] = np.nan
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    print(df.describe(include="all"))
    print("\\nInfo:")
    df.info()
    print("\\nMissing values:\\n", df.isna().sum())

    clean = df.copy()
    clean["score"] = clean["score"].fillna(clean["score"].median())
    numeric = clean.select_dtypes(include="number")
    for col in numeric.columns:
        plt.figure()
        sns.histplot(clean[col], kde=True)
        plt.title(f"Distribution of {col}")
        plt.tight_layout()
        plt.savefig(out / f"distribution_{col}.png")
        plt.close()

    plt.figure(figsize=(7, 5))
    sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Numeric Feature Correlation")
    plt.tight_layout()
    plt.savefig(out / "correlation_heatmap.png")
    plt.close()

    plt.figure()
    clean["department"].value_counts().head(10).plot(kind="bar")
    plt.title("Top Category Counts")
    plt.tight_layout()
    plt.savefig(out / "top_categories.png")
    plt.close()

    print("\\nFive observations:")
    print("1. The dataset contains 200 synthetic student records.")
    print("2. Score has three intentionally missing values before cleaning.")
    print("3. Study hours span a wider range than attendance's percentage scale.")
    print("4. Department is categorical and should not be treated as a continuous number.")
    print("5. Correlation describes linear association, not causation.")
    print(f"Plots saved in: {out}")

if __name__ == "__main__":
    main()

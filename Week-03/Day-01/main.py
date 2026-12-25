from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def main():
    rng = np.random.default_rng(42)
    n = 300
    X = pd.DataFrame({"size_sqft": rng.normal(1500, 400, n).clip(400),
                      "bedrooms": rng.integers(1, 6, n),
                      "age_years": rng.normal(20, 10, n).clip(0, 60)})
    y = 150 * X["size_sqft"] + 20000 * X["bedrooms"] - 1000 * X["age_years"] + rng.normal(0, 15000, n)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
    models = {"Linear": LinearRegression(), "Ridge": Ridge(alpha=10), "Lasso": Lasso(alpha=10, max_iter=10000)}
    rows, predictions = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions[name] = pred
        rows.append({"model": name, "MSE": mean_squared_error(y_test, pred),
                     "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
                     "MAE": mean_absolute_error(y_test, pred), "R2": r2_score(y_test, pred)})
    results = pd.DataFrame(rows)
    print(results.to_string(index=False))
    linear = models["Linear"]
    print("Coefficients:", dict(zip(X.columns, linear.coef_)))
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    results.to_csv(out / "regression_comparison.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(y_test, predictions["Linear"], alpha=.7)
    axes[0].set(xlabel="Actual price", ylabel="Predicted price", title="Actual vs Predicted")
    axes[1].scatter(predictions["Linear"], y_test - predictions["Linear"], alpha=.7)
    axes[1].axhline(0, linestyle="--")
    axes[1].set(xlabel="Predicted price", ylabel="Residual", title="Residual Plot")
    fig.tight_layout()
    fig.savefig(out / "regression_diagnostics.png")
    plt.close(fig)

if __name__ == "__main__":
    main()

from pathlib import Path
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report

def main():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    model = Pipeline([("scale", StandardScaler()), ("classifier", LogisticRegression(max_iter=2000, C=1.0))])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    print("Accuracy:", round(accuracy_score(y_test, pred), 4))
    print("ROC-AUC:", round(roc_auc_score(y_test, prob), 4))
    print("Confusion matrix:\\n", confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, target_names=data.target_names))
    coef = pd.DataFrame({"feature": data.feature_names, "coefficient": model.named_steps["classifier"].coef_[0]})
    coef["absolute_effect"] = coef["coefficient"].abs()
    coef = coef.sort_values("absolute_effect", ascending=False)
    print("Top coefficients:\\n", coef.head())
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    coef.to_csv(out / "logistic_coefficients.csv", index=False)
    pd.DataFrame({"actual": y_test, "predicted": pred, "probability": prob}).to_csv(out / "classification_predictions.csv", index=False)

if __name__ == "__main__":
    main()

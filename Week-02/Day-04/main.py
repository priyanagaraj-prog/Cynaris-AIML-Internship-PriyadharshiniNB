from pathlib import Path
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

def main():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.2, random_state=42, stratify=y
    )
    pipeline = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=2000))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(pipeline, X_train, y_train, cv=cv,
                            scoring=["accuracy", "precision", "recall", "f1"])
    print("CV metrics:")
    for metric in ["test_accuracy", "test_precision", "test_recall", "test_f1"]:
        print(metric, round(scores[metric].mean(), 4), "+/-", round(scores[metric].std(), 4))
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    print("\\nHoldout confusion matrix:\\n", confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, target_names=data.target_names))
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    pd.DataFrame(scores).to_csv(out / "cross_validation_scores.csv", index=False)

if __name__ == "__main__":
    main()

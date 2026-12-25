from pathlib import Path
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score

def main():
    data = load_wine(as_frame=True)
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "SVM RBF": Pipeline([("scale", StandardScaler()), ("model", SVC(kernel="rbf", C=1))]),
        "SVM Linear": Pipeline([("scale", StandardScaler()), ("model", SVC(kernel="linear", C=1))]),
        "KNN k=5": Pipeline([("scale", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=5))]),
    }
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        rows.append({"model": name, "test_accuracy": accuracy_score(y_test, pred),
                     "test_macro_f1": f1_score(y_test, pred, average="macro"),
                     "cv_mean": cv_scores.mean(), "cv_std": cv_scores.std()})
    results = pd.DataFrame(rows)
    print(results.to_string(index=False))
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    results.to_csv(out / "svm_knn_comparison.csv", index=False)

if __name__ == "__main__":
    main()

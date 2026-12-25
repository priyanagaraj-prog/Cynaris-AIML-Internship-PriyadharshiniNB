from pathlib import Path
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import loguniform

def main():
    data = load_wine(as_frame=True)
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    pipe = Pipeline([("scale", StandardScaler()), ("svc", SVC())])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(pipe, {"svc__kernel": ["linear", "rbf"], "svc__C": [0.1, 1, 10, 100],
                               "svc__gamma": ["scale", "auto"]}, cv=cv, scoring="f1_macro", n_jobs=-1)
    grid.fit(X_train, y_train)
    grid_pred = grid.predict(X_test)
    print("Grid best params:", grid.best_params_)
    print("Grid CV macro-F1:", round(grid.best_score_, 4))
    print("Grid test accuracy/F1:", round(accuracy_score(y_test, grid_pred), 4), round(f1_score(y_test, grid_pred, average="macro"), 4))

    random_search = RandomizedSearchCV(pipe,
        {"svc__kernel": ["linear", "rbf"], "svc__C": loguniform(0.01, 100),
         "svc__gamma": ["scale", "auto"]},
        n_iter=20, cv=cv, scoring="f1_macro", random_state=42, n_jobs=-1)
    random_search.fit(X_train, y_train)
    random_pred = random_search.predict(X_test)
    print("Random best params:", random_search.best_params_)
    print("Random CV macro-F1:", round(random_search.best_score_, 4))
    print("Random test accuracy/F1:", round(accuracy_score(y_test, random_pred), 4), round(f1_score(y_test, random_pred, average="macro"), 4))

    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    pd.DataFrame([
        {"search": "GridSearchCV", "best_cv_macro_f1": grid.best_score_, "test_accuracy": accuracy_score(y_test, grid_pred), "test_macro_f1": f1_score(y_test, grid_pred, average="macro"), "best_params": str(grid.best_params_)},
        {"search": "RandomizedSearchCV", "best_cv_macro_f1": random_search.best_score_, "test_accuracy": accuracy_score(y_test, random_pred), "test_macro_f1": f1_score(y_test, random_pred, average="macro"), "best_params": str(random_search.best_params_)},
    ]).to_csv(out / "hyperparameter_search_comparison.csv", index=False)

if __name__ == "__main__":
    main()

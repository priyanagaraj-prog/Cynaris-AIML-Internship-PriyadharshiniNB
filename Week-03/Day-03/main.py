from pathlib import Path
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def main():
    data = load_iris(as_frame=True)
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    rows = []
    for depth in [1, 2, 3, 5, None]:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
        tree.fit(X_train, y_train)
        rows.append({"max_depth": str(depth), "train_accuracy": accuracy_score(y_train, tree.predict(X_train)),
                     "test_accuracy": accuracy_score(y_test, tree.predict(X_test)),
                     "cv_mean": cross_val_score(tree, X, y, cv=5).mean()})
    print("Tree depth comparison:\\n", pd.DataFrame(rows).to_string(index=False))
    tree = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
    print("\\nRules:\\n", export_text(tree, feature_names=list(X.columns)))
    forest = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_train, y_train)
    importance = pd.DataFrame({"feature": X.columns, "importance": forest.feature_importances_}).sort_values("importance", ascending=False)
    print("\\nRandom forest accuracy:", accuracy_score(y_test, forest.predict(X_test)))
    print(importance)
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "tree_depth_comparison.csv", index=False)
    importance.to_csv(out / "forest_feature_importance.csv", index=False)

if __name__ == "__main__":
    main()

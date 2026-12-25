from pathlib import Path
import pandas as pd

def main():
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    source = pd.DataFrame({
        "student_id": [1, 2, 3, 4, 5, 5],
        "name": ["Asha", "Bala", "Charan", "Divya", "Eshan", "Eshan"],
        "age": [20, 21, None, 22, 20, 20],
        "score": [82, 91, 75, None, 88, 88],
    })
    raw = out / "raw_students.csv"
    source.to_csv(raw, index=False)
    df = pd.read_csv(raw)
    print("Loaded:", raw)
    print("Shape:", df.shape)
    print("Dtypes:\\n", df.dtypes)
    print("Missing values:\\n", df.isna().sum())
    print("Duplicate rows:", df.duplicated().sum())

    cleaned = df.drop_duplicates().copy()
    cleaned["age"] = cleaned["age"].fillna(cleaned["age"].median())
    cleaned["score"] = cleaned["score"].fillna(cleaned["score"].median())
    cleaned.to_csv(out / "cleaned_students.csv", index=False)
    print("Cleaned preview:\\n", cleaned.head())
    print("Remaining missing values:", int(cleaned.isna().sum().sum()))

if __name__ == "__main__":
    main()

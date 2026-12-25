from pathlib import Path
import pandas as pd

def main():
    df = pd.DataFrame({
        "region": ["South", "North", "South", "West", "North", "West"],
        "product": ["A", "A", "B", "A", "B", "B"],
        "units": [10, 8, 15, 7, 12, 9],
        "revenue": [1000, 800, 2100, 700, 1800, 1350],
    })
    print("Shape:", df.shape)
    print("Dtypes:\\n", df.dtypes)
    print("Head:\\n", df.head(10))

    filtered = df.loc[df["units"] >= 9]
    grouped = df.groupby("region", as_index=False)["revenue"].sum()
    product_info = pd.DataFrame({"product": ["A", "B"], "category": ["Basic", "Premium"]})
    merged = df.merge(product_info, on="product", how="left")
    pivot = df.pivot_table(index="region", columns="product", values="revenue", aggfunc="sum", fill_value=0)
    print("\\nFiltered:\\n", filtered)
    print("\\nGrouped revenue:\\n", grouped)
    print("\\nMerged:\\n", merged)
    print("\\nPivot table:\\n", pivot)

    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    csv_path = out / "cleaned_sales.csv"
    parquet_path = out / "cleaned_sales.parquet"
    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False)
    print(f"CSV bytes: {csv_path.stat().st_size}; Parquet bytes: {parquet_path.stat().st_size}")

if __name__ == "__main__":
    main()

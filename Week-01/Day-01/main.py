import numpy as np
import pandas as pd

def main():
    one_d = np.array([12, 18, 25, 31, 44], dtype=float)
    two_d = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
    three_d = np.arange(24).reshape(2, 3, 4)
    print("Shapes:", one_d.shape, two_d.shape, three_d.shape)

    # Broadcasting and vectorised operations, without Python loops.
    standardized = (two_d - two_d.mean(axis=0)) / two_d.std(axis=0)
    matrix_product = two_d @ two_d.T
    print("Standardized matrix:\\n", standardized.round(3))
    print("Matrix product:\\n", matrix_product)

    df = pd.DataFrame({"study_hours": [1, 2, 3, 4, 5], "score": [48, 55, 67, 79, 91]})
    numeric = df.to_numpy()
    print("Column means:", numeric.mean(axis=0))
    print("Column std:", numeric.std(axis=0))
    print("Correlation:\\n", df.corr().round(3))

if __name__ == "__main__":
    main()

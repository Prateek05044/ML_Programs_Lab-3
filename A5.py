import pandas as pd
from scipy.spatial.distance import minkowski
from A4_minkowski_distance import minkowski_distance

if __name__ == "__main__":
    crime = pd.read_csv("crime.csv")
    X = crime.iloc[:2, 3:].values

    for p in [1, 2, 3]:
        print(
            f"p={p}",
            "Custom:", minkowski_distance(X[0], X[1], p),
            "SciPy:", minkowski(X[0], X[1], p)
        )

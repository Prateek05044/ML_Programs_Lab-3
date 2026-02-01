import numpy as np
import pandas as pd

# Mean of feature vectors
def mean_vector(X):
    return np.mean(X, axis=0)

# Standard deviation of feature vectors
def std_vector(X):
    return np.std(X, axis=0)


if __name__ == "__main__":
    crime = pd.read_csv("crime.csv")

    # Total crime across all categories
    crime["Total_Crime"] = crime.iloc[:, 3:].sum(axis=1)

    # Binary class creation
    crime["Class"] = np.where(
        crime["Total_Crime"] > crime["Total_Crime"].median(), 1, 0
    )

    X = crime[["Total_Crime"]].values
    y = crime["Class"].values

    X0 = X[y == 0]
    X1 = X[y == 1]

    centroid0 = mean_vector(X0)
    centroid1 = mean_vector(X1)

    print("Class 0 Spread:", std_vector(X0))
    print("Class 1 Spread:", std_vector(X1))
    print("Inter-class Distance:", np.linalg.norm(centroid0 - centroid1))

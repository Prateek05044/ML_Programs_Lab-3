import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Custom Minkowski distance
def minkowski_distance(A, B, p):
    return sum(abs(a - b) ** p for a, b in zip(A, B)) ** (1 / p)


if __name__ == "__main__":
    crime = pd.read_csv("crime.csv")
    X = crime.iloc[:2, 3:].values  # any two vectors

    p_values = range(1, 11)
    distances = [minkowski_distance(X[0], X[1], p) for p in p_values]

    plt.plot(p_values, distances)
    plt.xlabel("p value")
    plt.ylabel("Distance")
    plt.title("Minkowski Distance vs p")
    plt.show()

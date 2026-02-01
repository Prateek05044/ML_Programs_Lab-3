import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if __name__ == "__main__":
    crime = pd.read_csv("crime.csv")
    feature = crime.iloc[:, 3:].sum(axis=1).values

    # Histogram computation
    hist, bins = np.histogram(feature, bins=10)

    print("Mean:", np.mean(feature))
    print("Variance:", np.var(feature))

    # Plot histogram
    plt.hist(feature, bins=10)
    plt.xlabel("Crime Count")
    plt.ylabel("Frequency")
    plt.title("Crime Distribution Histogram")
    plt.show()

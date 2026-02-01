import pandas as pd
from sklearn.model_selection import train_test_split

if __name__ == "__main__":
    crime = pd.read_csv("crime.csv")
    crime["Total_Crime"] = crime.iloc[:, 3:].sum(axis=1)
    crime["Class"] = (crime["Total_Crime"] > crime["Total_Crime"].median()).astype(int)

    X = crime[["Total_Crime"]].values
    y = crime["Class"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Class distribution in training set:", pd.Series(y_train).value_counts().to_dict())
    print("Class distribution in testing set:", pd.Series(y_test).value_counts().to_dict
    )

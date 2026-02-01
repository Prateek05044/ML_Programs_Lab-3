from sklearn.neighbors import KNeighborsClassifier
import pandas as pd
from sklearn.model_selection import train_test_split

if __name__ == "__main__":
    crime = pd.read_csv("crime.csv")
    crime["Total_Crime"] = crime.iloc[:, 3:].sum(axis=1)
    crime["Class"] = (crime["Total_Crime"] > crime["Total_Crime"].median()).astype(int)

    X = crime[["Total_Crime"]].values
    y = crime["Class"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(X_train, y_train)

    print("kNN model trained successfully")
    print("Training accuracy:", knn.score(X_train, y_train))
    print("Testing accuracy:", knn.score(X_test, y_test)) #Testing accuracy output
    
    predictions = knn.predict(X_test)
    print("Predicted:", predictions)
    print("Actual:", y_test)
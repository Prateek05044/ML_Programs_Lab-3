import numpy as np

def euclidean_norm(A):
    return np.sqrt(sum(a * a for a in A))

def custom_knn_predict(X_train, y_train, test_point, k):
    distances = []
    for i in range(len(X_train)):
        d = euclidean_norm(X_train[i] - test_point)
        distances.append((d, y_train[i]))
    distances.sort(key=lambda x: x[0])
    labels = [label for _, label in distances[:k]]
    return max(set(labels), key=labels.count)

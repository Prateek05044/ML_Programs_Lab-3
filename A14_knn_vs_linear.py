import numpy as np

Xb = np.c_[np.ones(len(X_train)), X_train]
theta = np.linalg.inv(Xb.T @ Xb) @ Xb.T @ y_train

X_test_b = np.c_[np.ones(len(X_test)), X_test]
y_pred = (X_test_b @ theta > 0.5).astype(int)

print("Linear Classifier Accuracy:", np.mean(y_pred == y_test))

import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

accuracies = []

for k in range(1, 12):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    accuracies.append(model.score(X_test, y_test))

plt.plot(range(1, 12), accuracies)
plt.xlabel("k")
plt.ylabel("Accuracy")
plt.title("Accuracy vs k")
plt.show()

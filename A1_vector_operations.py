import numpy as np

# Computes dot product of two vectors
def dot_product(A, B):
    if len(A) != len(B):
        raise ValueError("Vectors must have the same dimension")
    
    result = 0
    for a, b in zip(A, B):
        result += a * b
    return result
import math

# Computes Euclidean norm of a vector
def euclidean_norm(A):
    sum_sq = 0
    for a in A:
        sum_sq += a ** 2
    return math.sqrt(sum_sq)


if __name__ == "__main__":
    A = np.array([1, 2, 3])
    B = np.array([4, 5, 6])

    print("Custom Dot Product:", dot_product(A, B))
    print("NumPy Dot Product:", np.dot(A, B))

    print("Custom Norm:", euclidean_norm(A))
    print("NumPy Norm:", np.linalg.norm(A))

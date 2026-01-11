import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
# import matplotlib.pyplot as plt

#  1. Create synthetic dataset

X,y = make_moons(n_samples=1000, noise=0.2, random_state=42)
X = X.T #(2,1000)
Y = y.reshape(1,-1) #(1,1000)

# 2. Normalize features
X = (X - np.mean(X, axis=1, keepdims=True)) / np.std(X, axis=1, keepdims=True)

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(X.T, y.T, test_size=0.2, random_states=42)
X_train, X_test = X_train.T, X_test.T
y_train, y_test = y_train.T, y_test.T

# Helper functions

def sigmoid(z):
    return 1/ (1 + np.exp(-z))
 
def initialize_parameters(n_x,n_h,n_y):
    np.random.seed(1)
    W1 = np.random.randn(n_h, n_x) * 0.01
    b1 = np.zeros((n_h, 1))
    W2 = np.random.randn((n_y,n_h)) * 0.01
    b2 = np.zeros((n_y,1))
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}

def forward_propagation(X, parameters):
    W1, b1 = parameters["W1"], parameters["b1"]
    W2, b2 = parameters["W2"], parameters["b2"]
 
    Z1 = np.dot(W1, X) + b1
    A1 = np.tanh(Z1)
    Z2 = np.dot(W2, A1) + b2
    A2 = sigmoid(Z2)

    cache = {"Z1": Z1, "A1": A1, "Z2" :Z2, "A2": A2}
    return A2, cache

def compute_cost(A2, Y):
    m = Y.shape[1]
    cost = -np.sum(Y * np.log(A2) + (1 - Y) * np.log(1 - A2)) / m
    return np.squeeze(cost)

def backward_propagation(X, Y, parameters, cache):
    m = X.shape[1]
    W2 = parameters["W2"]
    A1, A2 = cache["A1"], cache
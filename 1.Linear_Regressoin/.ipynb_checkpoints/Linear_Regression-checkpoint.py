import numpy as np 

class LinearRegression:
    def __init__(self,*,alpha = 0.001,iters = 1000):
        self.lr = alpha
        self.iterations = iters
        self.weights = None
        self.bias = None
    def fit(self,X,y):
        if X.ndim == 1:
            X = X.to_numpy().reshape(1,-1)
        n_samples , n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias    = 0
        for i in range(self.iterations):
            y_hat = X@self.weights + self.bias
            dj_dw = (1/n_samples) * (X@(y_hat-y))
            dj_db = (1/n_samples) * (y_hat - y)
            self.weights = self.weights - self.lr * dj_dw
            self.bias    = self.bias    - self.lr * dj_db
    def predict(self,X):
        if X.ndim == 1:
            X = X.to_numpy().reshape(1,-1)
        y_hat = X@self.weights + self.bias
        return y_hat
        
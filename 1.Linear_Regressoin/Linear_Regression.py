import numpy as np 

class LinearRegression:
    def __init__(self,*,alpha = 0.001,iters = 1000):
        self.lr = alpha
        self.iterations = iters
        self.weights = None
        self.bias = None
    def cost(self,X,y):
        n_samples , _ = X.shape
        y_hat = X@self.weights + self.bias
        cost = ((1/(2*n_samples))*np.sum((y_hat-y)**2))
        return cost
    def fit(self,X,y):
        n_samples , n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias    = 0
        for i in range(self.iterations):
            y_hat = X@self.weights + self.bias
            dj_dw = (1/n_samples) * ((y_hat-y) @ X)
            dj_db = (1/n_samples) * np.sum(y_hat - y)
            self.weights = self.weights - self.lr * dj_dw
            self.bias    = self.bias    - self.lr * dj_db
            if i % 1000 == 0:
                print(f'Iteration ({i}) , Cost ({self.cost(X,y)})')
    def predict(self,X):
        y_hat = X@self.weights + self.bias
        return y_hat
        
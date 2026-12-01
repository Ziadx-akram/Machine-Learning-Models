import numpy as np


class LinearRegression:
    def __init__(self,regularization ='Ridge' ,alpha_= 0.01,lambda_=1.0,iterations=10000):
        self.weights = None
        self.bias    = 0.0
        self.iters   = iterations
        self.lr      = alpha_
        self.lambda_ = lambda_
        self.regularization = regularization
    def fit(self,X,y):
        m,n = X.shape
        self.weights, self.bias, dj_dw, dj_db = np.zeros(n),0,np.zeros(n),0
        match self.regularization:
            case 'Ridge':
                for _ in range(self.iters):
                    y_hat = (X @ self.weights) + self.bias
                    dj_dw = (1/m)*((X.T @ (y_hat - y)) + (2 * self.lambda_ * self.weights))
                    dj_db = (1/m)*np.sum(y_hat -y )
                    self.weights = self.weights - self.lr * dj_dw
                    self.bias    = self.bias    - self.lr * dj_db
            case 'Lasso':
                for _ in range(self.iters):
                    y_hat = (X @ self.weights) + self.bias
                    dj_dw = (y_hat - y) @ X + self.lambda_ 
                    dj_db = np.sum(y_hat - y)
                    self.weights = self.weights - self.lr * dj_dw
                    self.bias    = self.bias    - self.lr * dj_db
            case _:
                raise ValueError(f"Invalid Regularization: '{self.regularization}' ,Please use 'Ridge' or 'Lasso'")
    def predict(self,X):
        return (X @ self.weights + self.bias)
import numpy as np

class RigdeRegression:
    def __init__(self,regularization_param = 1.0):
        self.weights_ = None
        self.bias_    = 0.0
        self.lambda_  =regularization_param
    def fit(self,X,y):
        X,y    = np.array(X),np.array(y)
        X      = np.c_[np.ones((X.shape[0],1)),X]
        I      = np.eye(X.shape[1])
        I[0,0] = 0.0
        A      = np.linalg.inv(X.T @ X + self.lambda_ * I) @ X.T @ y
        self.weights_ = A[1:]
        self.bias_    = A[0]
        return self.weights_ , self.bias_
    def predict(self,X):
        X = np.array(X)
        preds = X @ self.weights_ + self.bias_
        return preds
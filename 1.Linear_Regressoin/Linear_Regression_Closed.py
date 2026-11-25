import numpy as np


class LinearRegressionClosed:
    def __init__(self):
        self.coffs_ = None
        self.bias_  = 0
    def fit(self,X,y):
        X,y = np.array(X),np.array(y)
        X = np.c_[np.ones((X.shape[0],1)),X] # make the First column to ones for the intercept 
        A = np.linalg.inv(X.T @ X) @ X.T @ y
        self.coffs_ = A[1:]
        self.bias_  = A[0]
        return self.coffs_,self.bias_
    def predict(self,X):
        preds = X @ self.coffs_ + self.bias_
        return preds

import numpy as np

class LogisticRegression():
    def __init__(self,iteration = 10000,alpha = 0.01):
        self.iters = iteration
        self.lr    = alpha
        self.weights = None
        self.bias    = None

    def _Sigmoid(self,z):
        z = np.clip(z, -500, 500)
        return (1/(1+np.exp(-z)))
    def _cost(self,X,y,w,b):
        m,n = X.shape
        z = X@w + b
        g_z = self._Sigmoid(z)
        eps = 1e-15
        g_z = np.clip(g_z, eps, 1 - eps)
        cost = np.sum(-(y)*np.log(g_z) - (1-y)*np.log(1-g_z))
        return (1/m)*cost
    def fit(self,X,y):
        m,n = X.shape
        self.weights,self.bias,dj_dw,dj_db = np.zeros(n),0,np.zeros(n),0
        for i in range(self.iters):
            z = X@self.weights + self.bias
            g_z = self._Sigmoid(z)
            dj_dw = (1/m)*(g_z - y) @ X
            dj_db = (1/m)*np.sum(g_z - y)
            self.weights = self.weights - self.lr * dj_dw
            self.bias = self.bias - self.lr * dj_db
            if i % 1000 == 0:
                print(f'Iteration: {i}, cost: {self._cost(X,y,self.weights,self.bias)}')
    def predict(self,X,threshold = 0.5):
        z = X@self.weights + self.bias
        g_z = self._Sigmoid(z)
        return (g_z >= threshold).astype(int)


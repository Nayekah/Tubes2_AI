import numpy as np
from models.base_model import BaseModel

class LogisticRegression(BaseModel):
    def __init__(self, learning_rate=0.01, max_iter=1000):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.weights = None
        self.bias = None
        self.threshold = 0.5

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0

        # gradient descent 
        for _ in range(self.max_iter):
            linear_output = np.dot(X, self.weights) + self.bias
            predictions = self._sigmoid(linear_output)

            gradient_w = (1 / n_samples) * np.dot(X.T, (predictions - y))
            gradient_b = (1 / n_samples) * np.sum(predictions - y)

            # update params 
            self.weights -= self.learning_rate * gradient_w
            self.bias -= self.learning_rate * gradient_b 


    def predict(self, X):
        linear_output = np.dot(X, self.weights) + self.bias 
        y_pred = self._sigmoid(linear_output)

        return (y_pred >= self.threshold).astype(int)


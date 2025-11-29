import numpy as np
from models.base_model import BaseModel

class LogisticRegressionModel(BaseModel):
    def __init__(self):
        pass 

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        pass 

    def predict(self, X):
        pass


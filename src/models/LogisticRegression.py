# https://web.stanford.edu/~jurafsky/slp3/old_feb24/5.pdf

import numpy as np
from .base_model import BaseModel

DTYPE = np.float32

class LogisticRegression(BaseModel):
    def __init__(
        self,
        learning_rate=0.1,
        max_iter=300,
        batch_size=64,
        lambda_reg=1e-4,
        tol=1e-4,
        fit_intercept=True,
        class_weight=None,
        random_state=None,
        verbose=0,
    ):
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.batch_size = int(batch_size)
        self.lambda_reg = float(lambda_reg)
        self.tol = float(tol)
        self.fit_intercept = bool(fit_intercept)
        self.class_weight = class_weight
        self.random_state = random_state
        self.verbose = int(verbose)

        self.classes_ = None
        self.n_classes_ = None
        self.n_features_in_ = None
        self.W_ = None  # (n_features, n_classes)
        self.b_ = None  # (n_classes,)
        self.class_weight_vec_ = None  # (n_classes,)

    def get_params(self, deep=True):
        return {
            "learning_rate": self.learning_rate,
            "max_iter": self.max_iter,
            "batch_size": self.batch_size,
            "lambda_reg": self.lambda_reg,
            "tol": self.tol,
            "fit_intercept": self.fit_intercept,
            "class_weight": self.class_weight,
            "random_state": self.random_state,
            "verbose": self.verbose,
        }

    def set_params(self, **params):
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter {key} for LogisticRegression.")
            setattr(self, key, value)
        return self

    def _init_params(self, n_features, n_classes):
        rng = np.random.RandomState(self.random_state)
        limit = 1.0 / np.sqrt(max(1, n_features))
        self.W_ = rng.uniform(-limit, limit, size=(n_features, n_classes)).astype(DTYPE)
        self.b_ = np.zeros(n_classes, dtype=DTYPE)
        self.n_features_in_ = n_features
        self.n_classes_ = n_classes

    @staticmethod
    def _softmax(scores):
        scores = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(scores, dtype=DTYPE)
        sum_exp = np.sum(exp_scores, axis=1, keepdims=True, dtype=DTYPE)
        return exp_scores / sum_exp

    def _init_class_weight_vec(self, y_idx, n_classes):
        n_samples = y_idx.shape[0]
        if self.class_weight is None:
            w = np.ones(n_classes, dtype=DTYPE)
        elif isinstance(self.class_weight, str) and self.class_weight == "balanced":
            counts = np.bincount(y_idx, minlength=n_classes).astype(DTYPE)
            counts[counts == 0] = 1.0
            w = (n_samples / (n_classes * counts)).astype(DTYPE)
        elif isinstance(self.class_weight, dict):
            w = np.ones(n_classes, dtype=DTYPE)
            for i, cls in enumerate(self.classes_):
                if cls in self.class_weight:
                    w[i] = DTYPE(self.class_weight[cls])
        else:
            raise ValueError("class_weight must be None, 'balanced', or dict.")
        self.class_weight_vec_ = w

    def _compute_loss_and_gradients(self, X, y_idx):
        # X: (n_samples, n_features), y_idx: (n_samples,)
        n_samples = X.shape[0]
        scores = X @ self.W_ + self.b_
        probs = self._softmax(scores)

        y_onehot = np.zeros_like(probs, dtype=DTYPE)
        y_onehot[np.arange(n_samples), y_idx] = 1.0

        if self.class_weight_vec_ is None:
            sample_weights = np.ones(n_samples, dtype=DTYPE)
        else:
            sample_weights = self.class_weight_vec_[y_idx].astype(DTYPE)

        # ----- loss -----
        eps = DTYPE(1e-15)
        log_probs = np.log(probs + eps, dtype=DTYPE)
        weighted_loss = -sample_weights * log_probs[np.arange(n_samples), y_idx]

        normalizer = np.sum(sample_weights, dtype=DTYPE)
        if normalizer <= 0:
            normalizer = DTYPE(1.0)

        data_loss = np.sum(weighted_loss, dtype=DTYPE) / normalizer
        reg_loss = DTYPE(0.5) * self.lambda_reg * np.sum(self.W_ * self.W_, dtype=DTYPE)
        loss = data_loss + reg_loss

        # ----- gradients -----
        diff = probs - y_onehot  # (n_samples, n_classes)
        diff *= sample_weights[:, None] / normalizer

        grad_W = X.T @ diff + self.lambda_reg * self.W_
        grad_b = np.sum(diff, axis=0)

        return loss, grad_W.astype(DTYPE), grad_b.astype(DTYPE)

    def fit(self, X, y):
        X = np.asarray(X, dtype=DTYPE)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError("X must be 2D array.")
        n_samples, n_features = X.shape

        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_classes = self.classes_.shape[0]
        if n_classes < 2:
            raise ValueError("Need at least 2 classes for logistic regression.")

        self._init_params(n_features, n_classes)
        self._init_class_weight_vec(y_idx, n_classes)

        rng = np.random.RandomState(self.random_state)
        prev_loss = np.inf

        for epoch in range(self.max_iter):
            indices = rng.permutation(n_samples)
            X_shuf = X[indices]
            y_shuf = y_idx[indices]

            for start in range(0, n_samples, self.batch_size):
                end = start + self.batch_size
                X_batch = X_shuf[start:end]
                y_batch = y_shuf[start:end]
                if X_batch.shape[0] == 0:
                    continue

                loss, grad_W, grad_b = self._compute_loss_and_gradients(X_batch, y_batch)
                self.W_ -= self.learning_rate * grad_W
                self.b_ -= self.learning_rate * grad_b

            # early stop right here
            if self.tol > 0 and (epoch % 10 == 0 or epoch == self.max_iter - 1):
                full_loss, _, _ = self._compute_loss_and_gradients(X, y_idx)
                if self.verbose:
                    print(f"Epoch {epoch:4d} - loss: {float(full_loss):.6f}")
                if prev_loss - float(full_loss) < self.tol:
                    if self.verbose:
                        print("Early stopping: loss improvement below tol.")
                    break
                prev_loss = float(full_loss)

        return self

    def _decision_function(self, X):
        X = np.asarray(X, dtype=DTYPE)
        if X.ndim != 2:
            raise ValueError("X must be 2D array.")
        if self.W_ is None or self.b_ is None:
            raise ValueError("Model is not fitted yet.")
        return X @ self.W_ + self.b_

    def predict_proba(self, X):
        scores = self._decision_function(X)
        return self._softmax(scores)

    def predict(self, X):
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]
    
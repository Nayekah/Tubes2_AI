import numpy as np
from .base_model import BaseModel


DTYPE = np.float32


class _BinarySVM:
    def __init__(
        self,
        C=1.0,
        kernel="rbf",
        degree=3,
        gamma=None,
        coef0=1.0,
        tol=1e-3,
        eps=1e-3,
        max_passes=5,
        max_iter=1000,
        random_state=None,
    ):
        self.C = float(C)
        self.kernel = kernel
        self.degree = int(degree)
        self.gamma = gamma
        self.coef0 = float(coef0)
        self.tol = float(tol)
        self.eps = float(eps)
        self.max_passes = int(max_passes)
        self.max_iter = int(max_iter)
        self.random_state = random_state

        self.X_ = None
        self.y_ = None
        self.alphas_ = None
        self.b_ = DTYPE(0.0)
        self.errors_ = None
        self.K_ = None
        self.gamma_ = None

        self.support_indices_ = None
        self.support_vectors_ = None
        self.support_y_ = None
        self.dual_coef_ = None

    def _compute_kernel_matrix(self, X):
        X = np.asarray(X, dtype=DTYPE)
        n_samples, n_features = X.shape

        if self.kernel == "linear":
            return (X @ X.T).astype(DTYPE, copy=False)

        if self.kernel == "poly":
            if self.gamma_ is None:
                self.gamma_ = DTYPE(1.0 / n_features)
            K_lin = X @ X.T
            return (self.gamma_ * K_lin + self.coef0) ** self.degree

        if self.kernel == "rbf":
            if self.gamma_ is None:
                self.gamma_ = DTYPE(1.0 / n_features)
            sq = np.sum(X**2, axis=1, dtype=DTYPE)
            K = sq[:, None] + sq[None, :] - DTYPE(2.0) * (X @ X.T)
            K = np.exp(-self.gamma_ * K).astype(DTYPE, copy=False)
            return K

        raise ValueError("Unsupported kernel")

    def _kernel_between(self, X1, X2):
        X1 = np.asarray(X1, dtype=DTYPE)
        X2 = np.asarray(X2, dtype=DTYPE)

        if self.kernel == "linear":
            return (X1 @ X2.T).astype(DTYPE, copy=False)

        if self.kernel == "poly":
            K_lin = X1 @ X2.T
            return (self.gamma_ * K_lin + self.coef0) ** self.degree

        if self.kernel == "rbf":
            X1_sq = np.sum(X1**2, axis=1, dtype=DTYPE)[:, None]
            X2_sq = np.sum(X2**2, axis=1, dtype=DTYPE)[None, :]
            K = X1_sq + X2_sq - DTYPE(2.0) * (X1 @ X2.T)
            return np.exp(-self.gamma_ * K, dtype=DTYPE)

        raise ValueError("Unsupported kernel")

    def _decision_function_index(self, i):
        return DTYPE(np.dot(self.alphas_ * self.y_, self.K_[:, i]) + self.b_)

    def _init_errors(self):
        n_samples = self.X_.shape[0]
        self.errors_ = np.zeros(n_samples, dtype=DTYPE)
        for i in range(n_samples):
            self.errors_[i] = self._decision_function_index(i) - self.y_[i]

    def _select_second_alpha(self, i, Ei, alphas, C, rng):
        non_bound = np.where((alphas > 0) & (alphas < C))[0]
        if non_bound.size > 1:
            max_diff = -1.0
            best_j = -1
            for j in non_bound:
                if j == i:
                    continue
                Ej = self.errors_[j]
                diff = abs(Ei - Ej)
                if diff > max_diff:
                    max_diff = diff
                    best_j = j
            if best_j >= 0:
                return best_j
        j = i
        n_samples = alphas.shape[0]
        while j == i:
            j = rng.randint(0, n_samples)
        return j

    def fit(self, X, y):
        X = np.asarray(X, dtype=DTYPE)
        y = np.asarray(y, dtype=DTYPE)
        assert set(np.unique(y)) == {-1.0, 1.0}

        n_samples, n_features = X.shape
        self.X_ = X
        self.y_ = y

        if self.kernel in ("rbf", "poly") and self.gamma is None:
            self.gamma_ = DTYPE(1.0 / n_features)
        else:
            self.gamma_ = DTYPE(self.gamma) if self.gamma is not None else None

        C = DTYPE(self.C)
        tol = DTYPE(self.tol)
        eps = DTYPE(self.eps)
        max_passes = self.max_passes
        max_iter = self.max_iter

        self.alphas_ = np.zeros(n_samples, dtype=DTYPE)
        self.b_ = DTYPE(0.0)
        self.K_ = self._compute_kernel_matrix(X)

        rng = np.random.RandomState(self.random_state)
        passes = 0
        iters = 0

        self._init_errors()

        while passes < max_passes and iters < max_iter:
            num_changed = 0
            for i in range(n_samples):
                Ei = self.errors_[i]
                yi = y[i]
                ai = self.alphas_[i]

                if (yi * Ei < -tol and ai < C) or (yi * Ei > tol and ai > 0):
                    j = self._select_second_alpha(i, Ei, self.alphas_, C, rng)
                    Ej = self.errors_[j]
                    yj = y[j]
                    aj = self.alphas_[j]

                    alpha_i_old = ai
                    alpha_j_old = aj

                    if yi != yj:
                        L = max(DTYPE(0.0), aj - ai)
                        H = min(C, C + aj - ai)
                    else:
                        L = max(DTYPE(0.0), ai + aj - C)
                        H = min(C, ai + aj)
                    if L == H:
                        continue

                    eta = DTYPE(2.0) * self.K_[i, j] - self.K_[i, i] - self.K_[j, j]
                    if eta >= 0:
                        continue

                    aj_new = aj - yj * (Ei - Ej) / eta
                    if aj_new > H:
                        aj_new = H
                    elif aj_new < L:
                        aj_new = L
                    if abs(aj_new - aj) < eps:
                        continue

                    self.alphas_[j] = aj_new
                    self.alphas_[i] = ai + yi * yj * (aj - aj_new)
                    ai_new = self.alphas_[i]
                    aj_new = self.alphas_[j]

                    b1 = (
                        self.b_
                        - Ei
                        - yi * (ai_new - alpha_i_old) * self.K_[i, i]
                        - yj * (aj_new - alpha_j_old) * self.K_[i, j]
                    )
                    b2 = (
                        self.b_
                        - Ej
                        - yi * (ai_new - alpha_i_old) * self.K_[i, j]
                        - yj * (aj_new - alpha_j_old) * self.K_[j, j]
                    )

                    b_old = self.b_
                    if 0 < ai_new < C:
                        self.b_ = b1
                    elif 0 < aj_new < C:
                        self.b_ = b2
                    else:
                        self.b_ = DTYPE(0.5) * (b1 + b2)

                    delta_ai = ai_new - alpha_i_old
                    delta_aj = aj_new - alpha_j_old
                    delta_b = self.b_ - b_old
                    for k in range(n_samples):
                        self.errors_[k] += (
                            yi * delta_ai * self.K_[i, k]
                            + yj * delta_aj * self.K_[j, k]
                            + delta_b
                        )

                    num_changed += 1

            if num_changed == 0:
                passes += 1
            else:
                passes = 0
            iters += 1

        sv_mask = self.alphas_ > 0
        self.support_indices_ = np.where(sv_mask)[0]
        self.support_vectors_ = self.X_[sv_mask]
        self.support_y_ = self.y_[sv_mask]
        self.dual_coef_ = self.alphas_[sv_mask] * self.support_y_
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=DTYPE)
        K = self._kernel_between(self.support_vectors_, X)
        return np.dot(self.dual_coef_, K) + self.b_

    def predict(self, X):
        scores = self.decision_function(X)
        return np.where(scores >= 0, DTYPE(1.0), DTYPE(-1.0))


class SVM(BaseModel):
    def __init__(
        self,
        C=1.0,
        kernel="rbf",
        degree=3,
        gamma=None,
        coef0=1.0,
        tol=1e-3,
        eps=1e-3,
        max_passes=5,
        max_iter=1000,
        random_state=None,
        multi_class="ovo",
    ):
        self.C = float(C)
        self.kernel = kernel
        self.degree = int(degree)
        self.gamma = gamma
        self.coef0 = float(coef0)
        self.tol = float(tol)
        self.eps = float(eps)
        self.max_passes = int(max_passes)
        self.max_iter = int(max_iter)
        self.random_state = random_state
        self.multi_class = multi_class

        self.classes_ = None
        self.is_binary_ = False
        self.binary_models_ = None

    def get_params(self, deep=True):
        return {
            "C": self.C,
            "kernel": self.kernel,
            "degree": self.degree,
            "gamma": self.gamma,
            "coef0": self.coef0,
            "tol": self.tol,
            "eps": self.eps,
            "max_passes": self.max_passes,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
            "multi_class": self.multi_class,
        }

    def set_params(self, **params):
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter {key} for SVM.")
            setattr(self, key, value)
        return self

    def _fit_binary(self, X, y):
        model = _BinarySVM(
            C=self.C,
            kernel=self.kernel,
            degree=self.degree,
            gamma=self.gamma,
            coef0=self.coef0,
            tol=self.tol,
            eps=self.eps,
            max_passes=self.max_passes,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        model.fit(X, y)
        return model

    def fit(self, X, y):
        X = np.asarray(X, dtype=DTYPE)
        y = np.asarray(y)

        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        if n_classes < 2:
            raise ValueError("Need at least 2 classes.")
        if self.multi_class != "ovo":
            raise ValueError("Only 'ovo' supported.")

        if n_classes == 2:
            self.is_binary_ = True
            y_bin = np.where(y == self.classes_[1], DTYPE(1.0), DTYPE(-1.0))
            model = self._fit_binary(X, y_bin)
            self.binary_models_ = [((self.classes_[0], self.classes_[1]), model)]
        else:
            self.is_binary_ = False
            models = []
            for i in range(n_classes):
                for j in range(i + 1, n_classes):
                    c1 = self.classes_[i]
                    c2 = self.classes_[j]
                    mask = (y == c1) | (y == c2)
                    X_ij = X[mask]
                    y_ij = np.where(y[mask] == c1, DTYPE(1.0), DTYPE(-1.0))
                    model = self._fit_binary(X_ij, y_ij)
                    models.append(((c1, c2), model))
            self.binary_models_ = models
        return self

    def decision_function(self, X):
        if not self.is_binary_:
            raise NotImplementedError("decision_function only for binary.")
        return self.binary_models_[0][1].decision_function(X)

    def predict(self, X):
        X = np.asarray(X, dtype=DTYPE)
        n_samples = X.shape[0]

        if self.is_binary_:
            scores = self.binary_models_[0][1].decision_function(X)
            c_neg, c_pos = self.binary_models_[0][0]
            return np.where(scores >= 0, c_pos, c_neg)

        n_classes = len(self.classes_)
        votes = np.zeros((n_samples, n_classes), dtype=int)
        for (c1, c2), model in self.binary_models_:
            idx1 = np.where(self.classes_ == c1)[0][0]
            idx2 = np.where(self.classes_ == c2)[0][0]
            pred = model.predict(X)
            votes[pred == 1.0, idx1] += 1
            votes[pred == -1.0, idx2] += 1
        best = np.argmax(votes, axis=1)
        return self.classes_[best]

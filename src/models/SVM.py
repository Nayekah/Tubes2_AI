import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Tuple
from models.base_model import BaseModel


@dataclass
class KernelParams:
    kernel: str = "rbf"
    degree: int = 3
    gamma: Optional[float] = None
    coef0: float = 1.0


@dataclass
class SMOParams:
    C: float = 1.0
    tol: float = 1e-3
    max_passes: int = 10
    max_iter: int = 1000
    random_state: int = 42


class _BinarySVM:
    def __init__(self, kernel_params: Optional[KernelParams] = None,smo_params: Optional[SMOParams] = None):
        self.kernel_params = kernel_params or KernelParams()
        self.smo_params = smo_params or SMOParams()

        self.X_: Optional[np.ndarray] = None
        self.y_: Optional[np.ndarray] = None
        self.alphas_: Optional[np.ndarray] = None
        self.b_: float = 0.0
        self.K_: Optional[np.ndarray] = None

        self.support_indices_: Optional[np.ndarray] = None
        self.support_vectors_: Optional[np.ndarray] = None
        self.support_alphas_: Optional[np.ndarray] = None
        self.support_labels_: Optional[np.ndarray] = None
        self.w_: Optional[np.ndarray] = None

    def _compute_kernel(self, x: np.ndarray, z: np.ndarray) -> float:
        k = self.kernel_params.kernel
        degree = self.kernel_params.degree
        coef0 = self.kernel_params.coef0
        gamma = self.kernel_params.gamma

        if k == "linear":
            return float(np.dot(x, z))

        if gamma is None:
            gamma_val = 1.0 / x.shape[0]
        else:
            gamma_val = gamma

        if k == "poly":
            return float((gamma_val * np.dot(x, z) + coef0) ** degree)
        elif k == "rbf":
            diff = x - z
            return float(np.exp(-gamma_val * np.dot(diff, diff)))
        else:
            raise ValueError(f"Unknown kernel: {k}")

    def _compute_kernel_matrix(self, X: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]
        K = np.zeros((n_samples, n_samples), dtype=float)
        for i in range(n_samples):
            xi = X[i]
            for j in range(i, n_samples):
                val = self._compute_kernel(xi, X[j])
                K[i, j] = val
                K[j, i] = val
        return K

    def _decision_function_index(self, i: int) -> float:
        return float(np.sum(self.alphas_ * self.y_ * self.K_[:, i]) + self.b_)

    def _decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.support_vectors_ is None:
            raise RuntimeError("Model is not fitted yet.")

        X = np.asarray(X, dtype=float)
        n_samples = X.shape[0]
        scores = np.zeros(n_samples, dtype=float)

        if self.kernel_params.kernel == "linear" and self.w_ is not None:
            scores = X @ self.w_ + self.b_
            return scores

        for i in range(n_samples):
            s = 0.0
            x = X[i]
            for alpha, y_sv, sv in zip(
                self.support_alphas_, self.support_labels_, self.support_vectors_
            ):
                s += alpha * y_sv * self._compute_kernel(x, sv)
            scores[i] = s + self.b_

        return scores

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_BinarySVM":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        n_samples, _ = X.shape
        C = self.smo_params.C
        tol = self.smo_params.tol
        max_passes = self.smo_params.max_passes
        max_iter = self.smo_params.max_iter
        rng = np.random.RandomState(self.smo_params.random_state)

        self.X_ = X
        self.y_ = y
        self.alphas_ = np.zeros(n_samples, dtype=float)
        self.b_ = 0.0

        self.K_ = self._compute_kernel_matrix(X)

        passes = 0
        iters = 0

        while passes < max_passes and iters < max_iter:
            num_changed_alphas = 0

            for i in range(n_samples):
                Ei = self._decision_function_index(i) - y[i]

                if ((y[i] * Ei < -tol and self.alphas_[i] < C) or
                    (y[i] * Ei > tol and self.alphas_[i] > 0)):

                    j = i
                    while j == i:
                        j = rng.randint(0, n_samples)

                    Ej = self._decision_function_index(j) - y[j]

                    alpha_i_old = self.alphas_[i]
                    alpha_j_old = self.alphas_[j]

                    if y[i] != y[j]:
                        L = max(0.0, self.alphas_[j] - self.alphas_[i])
                        H = min(C, C + self.alphas_[j] - self.alphas_[i])
                    else:
                        L = max(0.0, self.alphas_[i] + self.alphas_[j] - C)
                        H = min(C, self.alphas_[i] + self.alphas_[j])

                    if L == H:
                        continue

                    eta = 2.0 * self.K_[i, j] - self.K_[i, i] - self.K_[j, j]
                    if eta >= 0:
                        continue

                    self.alphas_[j] -= y[j] * (Ei - Ej) / eta

                    if self.alphas_[j] > H:
                        self.alphas_[j] = H
                    elif self.alphas_[j] < L:
                        self.alphas_[j] = L

                    if abs(self.alphas_[j] - alpha_j_old) < 1e-5:
                        continue

                    self.alphas_[i] += y[i] * y[j] * (alpha_j_old - self.alphas_[j])

                    b1 = (self.b_ - Ei
                          - y[i] * (self.alphas_[i] - alpha_i_old) * self.K_[i, i]
                          - y[j] * (self.alphas_[j] - alpha_j_old) * self.K_[i, j])
                    b2 = (self.b_ - Ej
                          - y[i] * (self.alphas_[i] - alpha_i_old) * self.K_[i, j]
                          - y[j] * (self.alphas_[j] - alpha_j_old) * self.K_[j, j])

                    if 0 < self.alphas_[i] < C:
                        self.b_ = b1
                    elif 0 < self.alphas_[j] < C:
                        self.b_ = b2
                    else:
                        self.b_ = 0.5 * (b1 + b2)

                    num_changed_alphas += 1

            if num_changed_alphas == 0:
                passes += 1
            else:
                passes = 0

            iters += 1

        sv_mask = self.alphas_ > 1e-8
        self.support_indices_ = np.where(sv_mask)[0]
        self.support_vectors_ = self.X_[sv_mask]
        self.support_alphas_ = self.alphas_[sv_mask]
        self.support_labels_ = self.y_[sv_mask]

        if self.kernel_params.kernel == "linear":
            self.w_ = np.sum(
                (self.support_alphas_ * self.support_labels_)[:, None] * self.support_vectors_,
                axis=0,
            )
        else:
            self.w_ = None

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self._decision_function(X)
        return np.where(scores >= 0.0, 1.0, -1.0)


class SVM(BaseModel):
    def __init__(
        self,
        C: float = 1.0,
        kernel: str = "rbf",
        degree: int = 3,
        gamma: Optional[float] = None,
        coef0: float = 1.0,
        tol: float = 1e-3,
        max_passes: int = 10,
        max_iter: int = 1000,
        random_state: int = 42,
        multi_class: str = "ovo",
    ):
        self.kernel_params = KernelParams(
            kernel=kernel,
            degree=degree,
            gamma=gamma,
            coef0=coef0,
        )
        self.smo_params = SMOParams(
            C=C,
            tol=tol,
            max_passes=max_passes,
            max_iter=max_iter,
            random_state=random_state,
        )
        self.multi_class = multi_class

        self.classes_: Optional[np.ndarray] = None
        self.class_to_index_: Optional[dict] = None
        self.models_: List[Tuple[object, object, _BinarySVM]] = []

    def _create_binary_svm_for_pair(self, pair_seed: int) -> _BinarySVM:
        params = SMOParams(
            C=self.smo_params.C,
            tol=self.smo_params.tol,
            max_passes=self.smo_params.max_passes,
            max_iter=self.smo_params.max_iter,
            random_state=pair_seed,
        )
        return _BinarySVM(kernel_params=self.kernel_params, smo_params=params)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVM":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        self.class_to_index_ = {c: idx for idx, c in enumerate(self.classes_)}

        if n_classes < 2:
            raise ValueError("Need at least 2 classes for SVM.")

        if self.multi_class != "ovo":
            raise ValueError("Only multi_class='ovo' is implemented.")

        self.models_ = []
        base_seed = self.smo_params.random_state
        pair_id = 0

        for i in range(n_classes):
            for j in range(i + 1, n_classes):
                ci = self.classes_[i]
                cj = self.classes_[j]

                mask = (y == ci) | (y == cj)
                X_ij = X[mask]
                y_ij = y[mask]

                y_binary = np.where(y_ij == ci, 1.0, -1.0)

                pair_seed = int(base_seed + pair_id * 31)
                pair_id += 1

                svm_bin = self._create_binary_svm_for_pair(pair_seed)
                svm_bin.fit(X_ij, y_binary)

                self.models_.append((ci, cj, svm_bin))

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("Model is not fitted yet.")

        X = np.asarray(X, dtype=float)
        n_samples = X.shape[0]
        n_classes = len(self.classes_)

        votes = np.zeros((n_samples, n_classes), dtype=int)

        for ci, cj, svm_bin in self.models_:
            preds = svm_bin.predict(X)
            idx_ci = self.class_to_index_[ci]
            idx_cj = self.class_to_index_[cj]

            votes[preds == 1.0, idx_ci] += 1
            votes[preds == -1.0, idx_cj] += 1

        winner_indices = np.argmax(votes, axis=1)
        y_pred = self.classes_[winner_indices]
        return y_pred
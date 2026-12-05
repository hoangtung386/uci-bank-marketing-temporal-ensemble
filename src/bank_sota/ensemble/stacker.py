"""Level-2 meta-learners: NonNegLogitStacker and ContextGatedMoEStacker.

Non-negative weights keep each expert's contribution interpretable. ContextGatedMoEStacker
routes expert weights dynamically from macro/contact regime context plus cross-paradigm
epistemic disagreement, with L2 regularization to prevent overfitting on noisy label groups.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.preprocessing import StandardScaler


class NonNegLogitStacker:
    def __init__(self, l2: float = 1e-3) -> None:
        self.l2 = l2
        self.w: np.ndarray | None = None
        self.b: float = 0.0

    def fit(self, Z: np.ndarray, y: np.ndarray) -> NonNegLogitStacker:
        n, m = Z.shape

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w, b = theta[:m], theta[m]
            s = Z @ w + b
            p = expit(s)
            nll = np.mean(np.logaddexp(0.0, s) - y * s)
            loss = nll + self.l2 * np.sum(w**2)
            resid = (p - y) / n
            grad_w = Z.T @ resid + 2 * self.l2 * w
            grad_b = resid.sum()
            return loss, np.append(grad_w, grad_b)

        bounds = [(0.0, None)] * m + [(None, None)]
        res = minimize(
            objective,
            x0=np.zeros(m + 1),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
        )
        self.w = res.x[:m]
        self.b = float(res.x[m])
        return self

    def predict_logit(self, Z: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("stacker is not fitted")
        return Z @ self.w + self.b


class ContextGatedMoEStacker:
    """Context-Gated Log-Opinion Pool over heterogeneous expert logits.

    Learns gating weights g(c(x)) = Softmax(c(x) @ W_g + b_g) conditioned on standardized
    regime/disagreement context, affine expert scales alpha >= 0, and a global bias.
    """

    def __init__(self, l2_gate: float = 0.05, l2_scale: float = 1e-3) -> None:
        self.l2_gate = l2_gate
        self.l2_scale = l2_scale
        self._scaler: StandardScaler | None = None
        self.W_g: np.ndarray | None = None
        self.b_g: np.ndarray | None = None
        self.alpha: np.ndarray | None = None
        self.bias: float = 0.0

    def fit(self, Z: np.ndarray, C: np.ndarray, y: np.ndarray) -> ContextGatedMoEStacker:
        n, m = Z.shape
        self._scaler = StandardScaler().fit(C)
        Cs = self._scaler.transform(C)
        d = Cs.shape[1]

        # theta layout: [W_g (d*m), b_g (m), alpha (m), bias (1)]
        n_wg = d * m

        def unpack(theta: np.ndarray):
            W_g = theta[:n_wg].reshape(d, m)
            b_g = theta[n_wg : n_wg + m]
            alpha = theta[n_wg + m : n_wg + 2 * m]
            bias = theta[-1]
            return W_g, b_g, alpha, bias

        def objective(theta: np.ndarray) -> float:
            W_g, b_g, alpha, bias = unpack(theta)
            gates = softmax(Cs @ W_g + b_g, axis=1)  # (n, m)
            scaled_z = Z * alpha  # (n, m)
            s = np.sum(gates * scaled_z, axis=1) + bias
            nll = float(np.mean(np.logaddexp(0.0, s) - y * s))
            reg = self.l2_gate * float(np.sum(W_g**2)) + self.l2_scale * float(
                np.sum((alpha - 1.0) ** 2)
            )
            return nll + reg

        x0 = np.zeros(n_wg + 2 * m + 1)
        x0[n_wg + m : n_wg + 2 * m] = 1.0
        bounds = (
            [(-4.0, 4.0)] * (n_wg + m)
            + [(0.0, 3.0)] * m
            + [(-5.0, 5.0)]
        )
        res = minimize(objective, x0=x0, method="L-BFGS-B", bounds=bounds)
        self.W_g, self.b_g, self.alpha, self.bias = unpack(res.x)
        return self

    def predict_gates(self, C: np.ndarray) -> np.ndarray:
        if self._scaler is None or self.W_g is None or self.b_g is None:
            raise RuntimeError("context moe stacker is not fitted")
        Cs = self._scaler.transform(C)
        return softmax(Cs @ self.W_g + self.b_g, axis=1)

    def predict_logit(self, Z: np.ndarray, C: np.ndarray) -> np.ndarray:
        if self.alpha is None:
            raise RuntimeError("context moe stacker is not fitted")
        gates = self.predict_gates(C)
        return np.sum(gates * (Z * self.alpha), axis=1) + self.bias

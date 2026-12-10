"""Small NumPy learners that support sequential updates and federated training.

Why NumPy instead of scikit-learn: updates must work on single-class data
(Aachen has almost no LD cases), and federated protocols need direct access to
gradients / parameters. Both learners share one interface:

* ``init_state(n_features)``                      -> parameter vector
* ``train(state, X, y, w, budget, mu, anchor)``   -> new parameter vector
* ``predict_proba(state, X)``                     -> P(LD)
* ``loss_sum(state, X, y, w)``                    -> weighted log-loss sum

``mu``/``anchor`` add a proximal penalty ``mu/2 * ||state - anchor||^2`` that
limits forgetting when a model is updated on a second site (FedProx / L2-SP).
"""

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically safe logistic function."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def class_weights(n_pos: int, n_neg: int) -> dict:
    """'Balanced' class weights from (aggregated) class counts.

    Falls back to 1.0 when a class is absent, so one-class sites never crash.
    """
    n = n_pos + n_neg
    if n_pos == 0 or n_neg == 0:
        return {0: 1.0, 1: 1.0}
    return {0: n / (2.0 * n_neg), 1: n / (2.0 * n_pos)}


def sample_weights(y: np.ndarray, cw: dict) -> np.ndarray:
    """Per-sample weights from class weights."""
    return np.where(y == 1, cw[1], cw[0]).astype(float)


def _log_loss_terms(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


class LogRegLearner:
    """L2-regularised logistic regression trained by (proximal) Newton steps.

    Objective: ``sum_i w_i * logloss_i + l2/2 * ||beta||^2`` (intercept not
    penalised). Sites can share only ``suff_stats`` (gradient, Hessian) so that
    federated Newton equals pooled training exactly.
    """

    name = "logreg"

    def __init__(self, params: dict, seed: int):
        self.l2 = params.get("l2", 1.0)
        self.max_iter = params.get("max_iter", 25)
        self.tol = params.get("tol", 1e-6)
        self.max_step = 5.0

    def init_state(self, n_features: int) -> np.ndarray:
        return np.zeros(n_features + 1)

    @staticmethod
    def _design(X: np.ndarray) -> np.ndarray:
        return np.hstack([np.ones((len(X), 1)), X])

    def predict_proba(self, state: np.ndarray, X: np.ndarray) -> np.ndarray:
        return sigmoid(self._design(X) @ state)

    def loss_sum(self, state, X, y, w) -> float:
        return float((w * _log_loss_terms(self.predict_proba(state, X), y)).sum())

    def suff_stats(self, state, X, y, w) -> tuple:
        """Gradient and Hessian sums of the data term (what a site shares)."""
        Xd = self._design(X)
        p = sigmoid(Xd @ state)
        grad = Xd.T @ (w * (p - y))
        hess = (Xd * (w * p * (1 - p))[:, None]).T @ Xd
        return grad, hess

    def newton_step(self, state, grad, hess, mu=0.0, anchor=None) -> tuple:
        """One Newton step from summed statistics; returns (new_state, step_norm)."""
        pen = np.full_like(state, self.l2)
        pen[0] = 0.0
        grad = grad + pen * state
        hess = hess + np.diag(pen)
        if mu > 0:
            grad = grad + mu * (state - anchor)
            hess = hess + mu * np.eye(len(state))
        step = np.linalg.solve(hess + 1e-8 * np.eye(len(state)), grad)
        norm = float(np.linalg.norm(step))
        if norm > self.max_step:
            step *= self.max_step / norm
        return state - step, norm

    def train(self, state, X, y, w, budget=None, mu=0.0, anchor=None) -> np.ndarray:
        """Run up to ``budget`` Newton iterations (default ``max_iter``)."""
        state = state.copy()
        for _ in range(budget or self.max_iter):
            grad, hess = self.suff_stats(state, X, y, w)
            state, norm = self.newton_step(state, grad, hess, mu, anchor)
            if norm < self.tol:
                break
        return state


class MLPLearner:
    """One-hidden-layer MLP (ReLU) trained with minibatch Adam on weighted loss."""

    name = "mlp"

    def __init__(self, params: dict, seed: int):
        self.hidden = params.get("hidden", 16)
        self.lr = params.get("lr", 0.01)
        self.l2 = params.get("l2", 1e-3)
        self.batch_size = params.get("batch_size", 32)
        self.epochs = params.get("epochs", 100)
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self.n_features = None
        self._wmask = None

    def init_state(self, n_features: int) -> np.ndarray:
        h, rng = self.hidden, np.random.default_rng(self.seed)
        self.n_features = n_features
        w1 = rng.normal(0, np.sqrt(2.0 / n_features), n_features * h)
        w2 = rng.normal(0, np.sqrt(1.0 / h), h)
        theta = np.concatenate([w1, np.zeros(h), w2, np.zeros(1)])
        self._wmask = np.concatenate([np.ones(n_features * h), np.zeros(h),
                                      np.ones(h), np.zeros(1)])
        return theta

    def _unpack(self, theta):
        d, h = self.n_features, self.hidden
        i = d * h
        return (theta[:i].reshape(d, h), theta[i:i + h],
                theta[i + h:i + 2 * h], theta[i + 2 * h])

    def predict_proba(self, state, X):
        w1, b1, w2, b2 = self._unpack(state)
        return sigmoid(np.maximum(X @ w1 + b1, 0.0) @ w2 + b2)

    def loss_sum(self, state, X, y, w) -> float:
        return float((w * _log_loss_terms(self.predict_proba(state, X), y)).sum())

    def _grad(self, theta, X, y, w):
        w1, b1, w2, b2 = self._unpack(theta)
        a1 = X @ w1 + b1
        h = np.maximum(a1, 0.0)
        p = sigmoid(h @ w2 + b2)
        dz = w * (p - y) / len(y)
        dh = np.outer(dz, w2) * (a1 > 0)
        return np.concatenate([(X.T @ dh).ravel(), dh.sum(0), h.T @ dz, [dz.sum()]])

    def train(self, state, X, y, w, budget=None, mu=0.0, anchor=None) -> np.ndarray:
        """Run ``budget`` epochs (default ``epochs``) of Adam; optimiser state resets."""
        theta = state.copy()
        if len(y) == 0:
            return theta
        m, v, t = np.zeros_like(theta), np.zeros_like(theta), 0
        for _ in range(budget or self.epochs):
            order = self._rng.permutation(len(y))
            for s in range(0, len(y), self.batch_size):
                b = order[s:s + self.batch_size]
                g = self._grad(theta, X[b], y[b], w[b]) + self.l2 * self._wmask * theta
                if mu > 0:
                    g = g + mu * (theta - anchor)
                t += 1
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * g * g
                theta = theta - self.lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        return theta


def build_learner(model: str, params: dict, seed: int):
    """Create a learner by name ('logreg' or 'mlp')."""
    registry = {"logreg": LogRegLearner, "mlp": MLPLearner}
    if model not in registry:
        raise KeyError(f"Unknown model '{model}'. Available: {sorted(registry)}")
    return registry[model](params, seed)

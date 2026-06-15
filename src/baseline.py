import numpy as np


class ClassicalESN:
    """Стандартный ESN: случайная разреженная матрица, фиксированные веса, один leak rate."""

    def __init__(self, N=300, spectral_radius=0.95, sparsity=0.1, leak_rate=0.4, seed=None):
        self.N = N
        self.leak_rate = leak_rate
        rng = np.random.default_rng(seed)

        W = rng.normal(0.0, 1.0, size=(N, N))
        W *= rng.random((N, N)) < sparsity

        eigenvalues = np.linalg.eigvals(W)
        rho = np.max(np.abs(eigenvalues))
        self.W = W * (spectral_radius / rho) if rho > 0 else W
        self.W_in = rng.uniform(-0.1, 0.1, (N, 1))
        self.bias = rng.uniform(-0.05, 0.05, (N, 1))

    def simulate(self, u_series):
        T = u_series.shape[0]
        states = np.zeros((self.N, T))
        x = np.zeros((self.N, 1))

        for t in range(T):
            u_t = u_series[t, :].reshape(-1, 1)
            pre_activation = np.dot(self.W, x) + np.dot(self.W_in, u_t) + self.bias
            x = (1.0 - self.leak_rate) * x + self.leak_rate * np.tanh(pre_activation)
            states[:, t] = x.ravel()

        return states

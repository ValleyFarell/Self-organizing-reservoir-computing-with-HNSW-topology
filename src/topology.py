import numpy as np


class HNSWTopologyGenerator:
    """
    Генератор топологии резервуара на основе скелета иерархического графа HNSW.
    Поддерживает евклидову и упрощенную гиперболическую латентную геометрию.
    """

    def __init__(
        self,
        N=400,
        d=3,
        M=16,
        m_L=None,
        geometry="euclidean",
        curvature=-1.0,
        alpha_base=0.4,
        beta=2.0,
        rho_target=0.95,
        sigma_init=0.1,
        inhibitory_fraction=0.2,
    ):
        if M <= 1:
            raise ValueError("M должен быть больше 1.")

        self.N = N
        self.d = d
        self.M = M
        self.m_L = m_L if m_L is not None else 1.0 / np.log(M)
        self.geometry = geometry
        self.curvature = curvature
        self.alpha_base = alpha_base
        self.beta = beta
        self.rho_target = rho_target
        self.sigma_init = sigma_init
        self.inhibitory_fraction = inhibitory_fraction

    def generate(self, seed=None):
        rng = np.random.default_rng(seed)

        coords = self._sample_coordinates(rng)
        layers = np.floor(-np.log(rng.uniform(1e-12, 1.0, size=self.N)) * self.m_L).astype(int)
        max_layer = int(np.max(layers))

        adj_matrix = np.zeros((self.N, self.N), dtype=bool)
        dist_matrix = self._distance_matrix(coords)
        np.fill_diagonal(dist_matrix, np.inf)

        for layer in range(max_layer + 1):
            nodes_in_layer = np.where(layers >= layer)[0]
            if len(nodes_in_layer) <= 1:
                continue

            for node in nodes_in_layer:
                layer_dists = dist_matrix[node, nodes_in_layer]
                m_conn = self.M if layer > 0 else 2 * self.M
                m_conn = min(m_conn, len(nodes_in_layer) - 1)
                nearest_idx = nodes_in_layer[np.argsort(layer_dists)[:m_conn]]
                for nn in nearest_idx:
                    adj_matrix[node, nn] = True
                    adj_matrix[nn, node] = True

        W = np.zeros((self.N, self.N))
        edges = np.where(adj_matrix)
        W[edges] = rng.normal(0.0, self.sigma_init, size=len(edges[0]))

        num_inhibitory = int(self.N * self.inhibitory_fraction)
        neuron_types = np.ones(self.N)
        inhibitory_nodes = rng.choice(self.N, size=num_inhibitory, replace=False)
        neuron_types[inhibitory_nodes] = -1.0

        for source in range(self.N):
            W[:, source] = np.abs(W[:, source]) * neuron_types[source]

        W = self._scale_spectral_radius(W, self.rho_target, rng)
        leaks = self.alpha_base * (self.beta ** (-layers))
        W_in = rng.uniform(-0.1, 0.1, size=(self.N, 1))
        bias = rng.uniform(-0.05, 0.05, size=(self.N, 1))

        return W, W_in, bias, leaks, neuron_types, layers

    def _sample_coordinates(self, rng):
        raw_coords = rng.normal(0.0, 1.0, size=(self.N, self.d))
        norms = np.linalg.norm(raw_coords, axis=1, keepdims=True) + 1e-10
        directions = raw_coords / norms
        radius = rng.uniform(0.0, 1.0, size=(self.N, 1)) ** (1.0 / self.d)

        if self.geometry == "euclidean":
            return directions * radius
        if self.geometry == "hyperbolic":
            # Poincare ball: most points live closer to the boundary, which
            # creates hub-like neighborhoods typical for hyperbolic embeddings.
            boundary_radius = np.clip(radius ** 0.35, 0.0, 1.0 - 1e-6)
            return directions * boundary_radius

        raise ValueError(f"Неизвестная геометрия: {self.geometry!r}")

    def _distance_matrix(self, coords):
        if self.geometry == "euclidean":
            return np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)

        diff_norm_sq = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=2)
        norm_i_sq = np.sum(coords**2, axis=1)[:, None]
        norm_j_sq = np.sum(coords**2, axis=1)[None, :]
        denominator = np.maximum((1.0 - norm_i_sq) * (1.0 - norm_j_sq), 1e-12)
        argument = 1.0 + 2.0 * diff_norm_sq / denominator
        scale = 1.0 / np.sqrt(abs(self.curvature)) if self.curvature < 0 else 1.0
        return scale * np.arccosh(np.maximum(argument, 1.0))

    def _scale_spectral_radius(self, W, target, rng):
        v = rng.normal(0.0, 1.0, size=(self.N, 1))
        v /= np.linalg.norm(v) + 1e-10
        for _ in range(20):
            w_v = np.dot(W, v)
            norm = np.linalg.norm(w_v)
            if norm < 1e-12:
                break
            v = w_v / norm

        rho = np.abs(np.dot(v.T, np.dot(W, v)) / (np.dot(v.T, v) + 1e-10))[0, 0]
        if rho > 1e-10:
            W = W * (target / rho)
        return W

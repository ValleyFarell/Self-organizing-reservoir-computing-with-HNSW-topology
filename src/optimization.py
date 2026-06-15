import numpy as np

from .dynamics import LiquidReservoirDynamics
from .topology import HNSWTopologyGenerator


class TaskGenerator:
    """Генератор синтетических временных задач для резервуарных вычислений."""

    @staticmethod
    def available_tasks():
        return ["narma10", "narma30", "mackey_glass"]

    @staticmethod
    def generate(name="narma10", length=1000, seed=None):
        normalized = name.lower()
        if normalized == "narma10":
            return TaskGenerator.generate_narma(order=10, length=length, seed=seed)
        if normalized == "narma30":
            return TaskGenerator.generate_narma(order=30, length=length, seed=seed)
        if normalized == "mackey_glass":
            return TaskGenerator.generate_mackey_glass(length=length, seed=seed)
        raise ValueError(f"Неизвестная задача {name!r}. Доступно: {TaskGenerator.available_tasks()}")

    @staticmethod
    def generate_narma10(length=1000, seed=None):
        return TaskGenerator.generate_narma(order=10, length=length, seed=seed)

    @staticmethod
    def generate_narma(order=10, length=1000, seed=None):
        rng = np.random.default_rng(seed)
        u = rng.uniform(0.0, 0.5, size=length)
        y = np.zeros(length)

        for t in range(order, length):
            y[t] = (
                0.3 * y[t - 1]
                + 0.05 * y[t - 1] * np.sum(y[t - order:t])
                + 1.5 * u[t - order] * u[t - 1]
                + 0.1
            )

        return u.reshape(-1, 1), y.reshape(-1, 1)

    @staticmethod
    def generate_mackey_glass(length=1000, seed=None, tau=17, beta=0.2, gamma=0.1, n=10):
        rng = np.random.default_rng(seed)
        warmup = 200
        total = length + warmup + tau + 1
        x = np.empty(total)
        x[: tau + 1] = 1.2 + 0.01 * rng.normal(size=tau + 1)

        for t in range(tau, total - 1):
            delayed = x[t - tau]
            x[t + 1] = x[t] + beta * delayed / (1.0 + delayed**n) - gamma * x[t]

        series = x[warmup + tau:warmup + tau + length + 1]
        series = (series - np.mean(series)) / (np.std(series) + 1e-12)
        series = 0.25 + 0.2 * series
        u = series[:-1]
        y = series[1:]
        return u.reshape(-1, 1), y.reshape(-1, 1)


class LinearReadout:
    """Обучаемый выходной слой на базе ridge-регрессии."""

    def __init__(self, ridge_alpha=1e-3):
        self.ridge_alpha = ridge_alpha
        self.W_out = None

    def fit(self, X, y):
        n_features, _ = X.shape
        regularizer = self.ridge_alpha * np.eye(n_features)
        lhs = np.dot(X, X.T) + regularizer
        rhs = np.dot(X, y)
        self.W_out = np.linalg.solve(lhs, rhs).T

    def predict(self, X):
        if self.W_out is None:
            raise RuntimeError("LinearReadout нужно сначала обучить через fit().")
        return np.dot(self.W_out, X).T


class CMAESOptimizer:
    """Эволюционный мета-оптимизатор параметров топологии и пластичности."""

    def __init__(
        self,
        N=400,
        max_generations=15,
        population_size=12,
        sigma=0.5,
        mu_penalty=0.1,
        hierarchy_penalty=0.01,
        transient=200,
        task_name="narma10",
        task_length=1100,
        fixed_topology=None,
        plasticity_mode="calcium",
        weight_clip=5.0,
        reg_type="C",
        seed=None,
    ):
        self.N = N
        self.max_generations = max_generations
        self.population_size = population_size
        self.sigma = sigma
        self.mu_penalty = mu_penalty
        self.hierarchy_penalty = hierarchy_penalty
        self.transient = transient
        self.task_name = task_name
        self.task_length = task_length
        self.fixed_topology = fixed_topology or {}
        self.plasticity_mode = plasticity_mode
        self.weight_clip = weight_clip
        self.reg_type = reg_type
        self.rng = np.random.default_rng(seed)
        self.seed = 0 if seed is None else seed
        self.num_params = 6 + 4 + 4 * 9

    def decode_vector(self, vec):
        vec = np.clip(vec, -5.0, 5.0)

        topo_dict = {
            "d": int(np.clip(3 + (vec[0] + 5) * (7 / 10), 3, 10)),
            "M": int(np.clip(5 + (vec[1] + 5) * (25 / 10), 5, 30)),
            "alpha_base": float(np.clip(0.1 + (vec[2] + 5) * (0.6 / 10), 0.1, 0.7)),
            "beta": float(np.clip(1.2 + (vec[3] + 5) * (2.8 / 10), 1.2, 4.0)),
            "rho_target": float(np.clip(0.8 + (vec[4] + 5) * (0.3 / 10), 0.8, 1.1)),
            "sigma_init": float(np.clip(0.05 + (vec[5] + 5) * (0.25 / 10), 0.05, 0.3)),
        }
        topo_dict.update(self.fixed_topology)

        A, B, C, D = [float(value) for value in vec[6:10]]
        if self.reg_type == "B":
            A, B, C, D = [0.25 * value for value in (A, B, C, D)]
        elif self.reg_type == "C":
            A = float(np.clip(A, -1.0, 1.0))
            B = float(np.clip(B, -1.0, 1.0))
            C = float(np.clip(C, -1.0, 1.0))
            D = float(np.clip(D, -1.0, 1.0))

        layer_params = {}
        idx = 10
        for layer in range(4):
            eta_0 = float(np.clip(0.0001 + (vec[idx] + 5) * (0.02 / 10), 1e-5, 0.02))
            k_eta = float(np.clip(0.1 + (vec[idx + 1] + 5) * (5.0 / 10), 0.1, 5.0))
            gamma_0 = float(np.clip(0.0001 + (vec[idx + 2] + 5) * (0.02 / 10), 1e-5, 0.02))
            k_gamma = float(np.clip(0.1 + (vec[idx + 3] + 5) * (5.0 / 10), 0.1, 5.0))
            alpha_0 = float(np.clip(0.0001 + (vec[idx + 4] + 5) * (0.02 / 10), 1e-5, 0.02))
            k_alpha = float(np.clip(0.1 + (vec[idx + 5] + 5) * (5.0 / 10), 0.1, 5.0))
            tau_theta = float(np.clip(20.0 + (vec[idx + 6] + 5) * (180.0 / 10), 20.0, 200.0))
            tau_ca = float(np.clip(5.0 + (vec[idx + 7] + 5) * (45.0 / 10), 5.0, 50.0))
            s_target = float(np.clip(0.7 + (vec[idx + 8] + 5) * (0.8 / 10), 0.7, 1.5))
            layer_params[layer] = [
                A,
                B,
                C,
                D,
                eta_0,
                k_eta,
                gamma_0,
                k_gamma,
                alpha_0,
                k_alpha,
                tau_theta,
                tau_ca,
                s_target,
            ]
            idx += 9

        return topo_dict, layer_params

    def evaluate_fitness(self, vec, task_batch):
        topo_dict, layer_params = self.decode_vector(vec)
        generator = HNSWTopologyGenerator(
            N=self.N,
            d=topo_dict["d"],
            M=topo_dict["M"],
            geometry=topo_dict.get("geometry", "euclidean"),
            curvature=topo_dict.get("curvature", -1.0),
            alpha_base=topo_dict["alpha_base"],
            beta=topo_dict["beta"],
            rho_target=topo_dict["rho_target"],
            sigma_init=topo_dict["sigma_init"],
            inhibitory_fraction=topo_dict.get("inhibitory_fraction", 0.2),
        )

        try:
            W, W_in, bias, leaks, neuron_types, layers = generator.generate(seed=self.seed + 42)
            layers = np.clip(layers, 0, 3)
            adj_mask = (W != 0).astype(float)
            dynamics = LiquidReservoirDynamics(
                adj_mask,
                neuron_types,
                layers,
                layer_params,
                plasticity_mode=self.plasticity_mode,
                weight_clip=self.weight_clip,
            )
            u_train, y_train = task_batch["train"]
            states, _ = dynamics.simulate(W, W_in, bias, leaks, u_train)
        except (FloatingPointError, ValueError, np.linalg.LinAlgError, OverflowError):
            return 20.0

        if self.transient >= states.shape[1]:
            return 20.0

        X_train = states[:, self.transient:]
        Y_target = y_train[self.transient:, :]
        if np.any(~np.isfinite(X_train)):
            return 20.0

        readout = LinearReadout()
        try:
            readout.fit(X_train, Y_target)
            predictions = readout.predict(X_train)
            mse = float(np.mean((Y_target - predictions) ** 2))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            return 20.0

        singular_values = np.linalg.svd(X_train, compute_uv=False)
        total = np.sum(singular_values)
        if total < 1e-8:
            return 20.0
        normalized = singular_values / total
        entropy = -np.sum(normalized * np.log(normalized + 1e-10))
        effective_rank = np.exp(entropy)
        rank_penalty = -np.log(effective_rank / self.N + 1e-10)

        smooth_penalty = 0.0
        if self.hierarchy_penalty > 0:
            params = np.array([layer_params[layer][4:] for layer in range(4)])
            smooth_penalty = float(np.sum(np.diff(params, axis=0) ** 2))

        return mse + self.mu_penalty * rank_penalty + self.hierarchy_penalty * smooth_penalty

    def run_optimization(self):
        mean = np.zeros(self.num_params)
        covariance = np.eye(self.num_params)
        best_loss = float("inf")
        best_solution = mean.copy()
        history_loss = []

        for generation in range(self.max_generations):
            u_train, y_train = TaskGenerator.generate(
                self.task_name,
                length=self.task_length,
                seed=self.seed + 500 + generation,
            )
            task_batch = {"train": (u_train, y_train)}

            solutions = []
            fitness_values = []
            for _ in range(self.population_size):
                z = self.rng.multivariate_normal(np.zeros(self.num_params), covariance)
                solution = mean + self.sigma * z
                solutions.append(solution)
                fitness_values.append(self.evaluate_fitness(solution, task_batch))

            order = np.argsort(fitness_values)
            fitness_values = [fitness_values[i] for i in order]
            solutions = [solutions[i] for i in order]

            if fitness_values[0] < best_loss:
                best_loss = float(fitness_values[0])
                best_solution = solutions[0].copy()
            history_loss.append(best_loss)

            num_parents = max(1, self.population_size // 2)
            old_mean = mean.copy()
            mean = np.mean(solutions[:num_parents], axis=0)
            diff = np.array(solutions[:num_parents]) - old_mean
            covariance = 0.8 * covariance + 0.2 * np.dot(diff.T, diff) / num_parents
            covariance = (covariance + covariance.T) / 2.0
            values, vectors = np.linalg.eigh(covariance)
            covariance = np.dot(vectors, np.dot(np.diag(np.clip(values, 1e-4, 1e2)), vectors.T))

            print(
                f"Поколение {generation + 1:02d}/{self.max_generations} | "
                f"лучший loss: {best_loss:.6f} | loss поколения: {fitness_values[0]:.6f}"
            )

        return best_solution, best_loss, history_loss

import numpy as np


class LiquidReservoirDynamics:
    """
    Симуляция резервуара с локальным ABCD-правилом Хебба, Oja-стабилизацией,
    BCM-гомеостазом и жидкой модуляцией по локальному сигналу критичности.
    """

    def __init__(
        self,
        adj_mask,
        neuron_types,
        layers,
        layer_params,
        plasticity_mode="calcium",
        weight_clip=5.0,
        epsilon=1e-8,
    ):
        if plasticity_mode not in {"calcium", "ema", "bcm_reuse"}:
            raise ValueError("plasticity_mode должен быть одним из: calcium, ema, bcm_reuse.")

        self.adj_mask = adj_mask
        self.neuron_types = neuron_types
        self.layers = layers
        self.plasticity_mode = plasticity_mode
        self.weight_clip = weight_clip
        self.epsilon = epsilon
        self.N = len(neuron_types)

        self.A = np.array([layer_params[layer][0] for layer in layers])
        self.B = np.array([layer_params[layer][1] for layer in layers])
        self.C = np.array([layer_params[layer][2] for layer in layers])
        self.D = np.array([layer_params[layer][3] for layer in layers])
        self.eta_0 = np.array([layer_params[layer][4] for layer in layers])
        self.k_eta = np.array([layer_params[layer][5] for layer in layers])
        self.gamma_0 = np.array([layer_params[layer][6] for layer in layers])
        self.k_gamma = np.array([layer_params[layer][7] for layer in layers])
        self.alpha_0 = np.array([layer_params[layer][8] for layer in layers])
        self.k_alpha = np.array([layer_params[layer][9] for layer in layers])
        self.tau_theta = np.array([layer_params[layer][10] for layer in layers])
        self.tau_ca = np.array([layer_params[layer][11] for layer in layers])
        self.s_target = np.array([layer_params[layer][12] for layer in layers])

        self.post_neighbors = [np.where(adj_mask[:, source])[0] for source in range(self.N)]

    def simulate(self, W_initial, W_in, bias, leaks, u_series):
        T = u_series.shape[0]
        states = np.zeros((self.N, T))

        W = W_initial.copy()
        x = np.zeros((self.N, 1))
        theta = np.zeros((self.N, 1))
        calcium_trace = np.zeros((self.N, 1))
        ema_trace = np.zeros((self.N, 1))

        leak_col = leaks.reshape(-1, 1)
        tau_theta_col = self.tau_theta.reshape(-1, 1)
        tau_ca_col = self.tau_ca.reshape(-1, 1)
        excitatory_sources = self.neuron_types == 1
        inhibitory_sources = ~excitatory_sources

        for t in range(T):
            u_t = u_series[t, :].reshape(-1, 1)

            synaptic_input = np.dot(W, x) + np.dot(W_in, u_t) + bias
            x = (1.0 - leak_col) * x + leak_col * np.tanh(synaptic_input)
            states[:, t] = x.ravel()

            theta = (1.0 - 1.0 / (tau_theta_col + self.epsilon)) * theta + (
                1.0 / (tau_theta_col + self.epsilon)
            ) * (x**2)
            calcium_trace = (1.0 - 1.0 / (tau_ca_col + self.epsilon)) * calcium_trace + np.abs(x)
            ema_trace = (1.0 - 1.0 / (tau_ca_col + self.epsilon)) * ema_trace + (
                1.0 / (tau_ca_col + self.epsilon)
            ) * (x**2)

            activity_trace = self._select_activity_trace(calcium_trace, ema_trace, theta)
            s = self._local_branching_signal(activity_trace)

            eta = self.eta_0.reshape(-1, 1) * np.exp(
                -self.k_eta.reshape(-1, 1) * (s - self.s_target.reshape(-1, 1)) ** 2
            )
            gamma_BCM = self.gamma_0.reshape(-1, 1) * (
                1.0 + self.k_gamma.reshape(-1, 1) * np.abs(s - self.s_target.reshape(-1, 1))
            )
            alpha_Oja = self.alpha_0.reshape(-1, 1) * (
                1.0 + self.k_alpha.reshape(-1, 1) * (s - self.s_target.reshape(-1, 1)) ** 2
            )

            x_outer = np.dot(x, x.T)
            ABCD = (
                self.A.reshape(-1, 1) * x_outer
                + self.B.reshape(-1, 1) * np.dot(x, np.ones((1, self.N)))
                + self.C.reshape(-1, 1) * np.dot(np.ones((self.N, 1)), x.T)
                + self.D.reshape(-1, 1)
            )
            Oja = -alpha_Oja * (x**2) * W
            BCM = -gamma_BCM * ((x**2) - theta) * x_outer

            dW = eta * ABCD + Oja + BCM
            W += dW * self.adj_mask

            if self.weight_clip is not None and self.weight_clip > 0:
                W = np.clip(W, -self.weight_clip, self.weight_clip)

            W[:, excitatory_sources] = np.clip(W[:, excitatory_sources], 0.0, None)
            W[:, inhibitory_sources] = np.clip(W[:, inhibitory_sources], None, 0.0)

            if not np.all(np.isfinite(W)) or not np.all(np.isfinite(x)):
                raise FloatingPointError("Симуляция стала численно нестабильной.")

        return states, W

    def _select_activity_trace(self, calcium_trace, ema_trace, theta):
        if self.plasticity_mode == "calcium":
            return calcium_trace
        if self.plasticity_mode == "ema":
            return ema_trace
        return theta

    def _local_branching_signal(self, activity_trace):
        s = np.ones((self.N, 1))
        for source in range(self.N):
            neighbors = self.post_neighbors[source]
            if len(neighbors) > 0:
                s[source, 0] = np.mean(activity_trace[neighbors]) / (
                    activity_trace[source, 0] + self.epsilon
                )
        return np.clip(s, 0.0, 10.0)

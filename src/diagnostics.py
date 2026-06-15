import numpy as np

class CriticalityDiagnostics:
    """Модуль продвинутой статистической диагностики критических фазовых состояний сети."""
    @staticmethod
    def analyze_avalanches(states, threshold_quantile=0.5):
        N, T = states.shape
        activity_signal = np.abs(states)
        thresholds = np.quantile(activity_signal, threshold_quantile, axis=1, keepdims=True)
        
        active_matrix = (activity_signal > thresholds).astype(int)
        global_activity = np.sum(active_matrix, axis=0)
        mean_global = np.mean(global_activity)
        
        is_avalanche = global_activity > mean_global
        sizes = []
        durations = []
        
        current_size = 0
        current_dur = 0
        in_avalanche = False
        
        for t in range(T):
            if is_avalanche[t]:
                current_size += (global_activity[t] - mean_global)
                current_dur += 1
                in_avalanche = True
            else:
                if in_avalanche:
                    if current_size > 0:
                        sizes.append(current_size)
                        durations.append(current_dur)
                    current_size = 0
                    current_dur = 0
                    in_avalanche = False
                    
        return np.array(sizes), np.array(durations)

    @staticmethod
    def fit_power_law(data):
        if len(data) < 5:
            return 0.0, 1.0
        x_min = np.min(data)
        if x_min <= 0:
            x_min = 1e-5
            
        # Оценка максимального правдоподобия (MLE) для степенного закона
        tau = 1.0 + len(data) / np.sum(np.log(data / x_min))
        
        # Расчет статистики Колмогорова-Смирнова (проверка на степенное распределение)
        data_sorted = np.sort(data)
        n = len(data)
        cdf_empirical = np.arange(1, n + 1) / n
        cdf_theoretical = 1.0 - (x_min / data_sorted) ** (tau - 1.0)
        ks_stat = np.max(np.abs(cdf_empirical - cdf_theoretical))
        
        return tau, ks_stat

    @staticmethod
    def analyze_covariance_spectrum(states):
        X = states - np.mean(states, axis=1, keepdims=True)
        cov = np.dot(X, X.T) / states.shape[1]
        eigenvalues = np.linalg.eigvalsh(cov)
        eigenvalues = np.sort(eigenvalues)[::-1]
        
        valid_evs = eigenvalues[eigenvalues > 1e-9]
        if len(valid_evs) > 10:
            ranks = np.arange(1, len(valid_evs) + 1)
            log_ranks = np.log(ranks[:len(valid_evs)//2])
            log_evs = np.log(valid_evs[:len(valid_evs)//2])
            poly = np.polyfit(log_ranks, log_evs, 1)
            alpha = -poly[0]
        else:
            alpha = 0.0
            
        return eigenvalues, alpha
import math
import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from . import analysis as an

class Model:
    """
    Base class for network dynamics models.
    Provides shared parameters, integrators, FC estimators, and summary statistics.
    """

    def __init__(self, params):
        self.name = "Model"
        self.seed = params.get("seed", None) 
        self.set_seed()

        self.coupling = params.get("coupling", None)
        self.dt = params['dt']
        self.atol = params.get("atol", 1e-8)
        self.rtol = params.get("rtol", 1e-6)
        self.K = params["K"]
        self.N = self.K.shape[0]
        self.SC = self.K.copy()
 
        self.use_sparse = params.get("use_sparse", False)
        if self.use_sparse:
            self.K = sp.csr_matrix(self.K)

        self.batch_size = params.get("batch_size", 1)
        self.batched = self.batch_size > 1

        self.state_type = "real"
        self.FC_method = params.get("FC_method", "correlation")
        self.t_final = params["t_final"]
        self.T = int(self.t_final / self.dt)
        self.tau = params.get("tau", 1)
        self.t_start = params.get("t_start", self.tau * 5)
        self.noise_std = params.get("noise_std", None)
        self.integrator = params.get("integrator", "scipy")
        self.scipy_method = params.get("scipy_method", "RK45")
        self.scipy_max_step = params.get("scipy_max_step", 5*self.dt)
        self.method = params.get("method", "rk")
        self.stats = params.get("stats", False)
        self.stats_sample_perc = params.get("stats_sample_perc", 0.1)
        self.n_sims = params.get("n_sims", 1)
        self.n_omega = params.get("n_omega", None)
        self.n_theta0 = params.get("n_theta0", None)

        self.currents = params.get("currents", None)
        if self.currents is not None:
            self.currents = self.currents if self.batched else self.currents.flatten()
        self.currents_mean = params.get('currents_mean', 0.0)
        self.currents_std = params.get('currents_std', 0.0)
        self.currents_law = params.get('currents_law', 'normal')
        self.currents_clip_factor = params.get('currents_clip_factor', None)
        self.reset_currents_at_each_sim = params.get('reset_currents_at_each_sim', True)

        self.x0 = params.get("x0", None)
        if self.x0 is not None:
            self.x0 = self.x0 if self.batched else self.x0.flatten()
        self.x0_mean = params.get('x0_mean', 0.0)
        self.x0_std = params.get('x0_std', 0.0)
        self.x0_law = params.get('x0_law', 'normal')
        self.x0_clip_factor = params.get('x0_clip_factor', None)

        self.IE_ratio = params.get("IE_ratio", 1)

        self.t = None
        self.x = None
        self.signals = None
        self.x_samples = None
        self.stats_signals = None
        self.stats = None

    def get_params(self):
        """
        Return all non-callable public attributes as a parameter dictionary.
        """
        params = {}
        for attr in dir(self):
            if not attr.startswith('_'):
                value = getattr(self, attr)
                if not callable(value):
                    params[attr] = value
        return params

    @staticmethod
    def generate_distribution(shape, mean, std, law, clip_factor=None):
        """
        Generate values from the requested distribution.
        If clip_factor is set, apply symmetric clipping around the mean.
        """
        if law == 'normal':
            vals = np.random.normal(mean, std, shape)
        elif law == 'uniform':
            vals = np.random.uniform(mean - std, mean + std, shape)
        elif law == "cauchy":
            vals = np.random.standard_cauchy(shape) * std + mean
        elif law == "dirac":
            vals = np.ones(shape) * mean
        else:
            raise ValueError(f"Unknown distribution law: {law}")
            
        if clip_factor is not None:
            cutoff = float(clip_factor) * std
            vals = np.clip(vals, mean - cutoff, mean + cutoff)
            
        return vals
    
    def reset_x0(self, x0=None, out=False):
        """
        Reset initial conditions using state_type rules.
        Supports real, complex, and two-component states.
        """
        if x0 is not None:
            self.x0 = x0 if self.batched else x0.flatten()
            if out:
                return self.x0
        else:
            if self.state_type == "real":
                # In batched mode, sample one initial state per batch column.
                shape = (self.N, self.batch_size) if self.batched else self.N
                new_x0 = self.generate_distribution(shape, self.x0_mean, self.x0_std, self.x0_law, self.x0_clip_factor)

                if self.name.lower() in ["firing_rate_u", "firing_rate_u_fast"]:
                    new_x0 = np.clip(new_x0, -1, 1)

            elif self.state_type == "complex":
                shape = (self.N, self.batch_size) if self.batched else self.N
                theta = np.random.uniform(0, 2*np.pi, shape)
                radius = np.random.normal(self.x0_mean, self.x0_std, shape)
                new_x0 = radius * (np.cos(theta) + 1j * np.sin(theta))

            elif self.state_type == "double_dim" and self.name.lower() == "mpr":
                shape = (self.N, self.batch_size) if self.batched else self.N
                r0 = np.abs(self.generate_distribution(shape, self.x0_mean, self.x0_std, self.x0_law, self.x0_clip_factor))
                v0 = -self.currents_std/(np.pi*r0)
                new_x0 = np.vstack((r0, v0)) if not self.batched else np.vstack((r0, v0))

            elif self.state_type == "double_dim" and self.name.lower() == "painchaud":
                shape = (self.N, self.batch_size) if self.batched else self.N
                if self.alphas is None or self.betas is None or self.gammas is None:
                    self.reset_currents()
                A0 = np.clip(np.abs(self.generate_distribution(shape, self.x0_mean, self.x0_std, self.x0_law, self.x0_clip_factor)), 0, 1)
                S0 = np.clip(np.abs(np.ones_like(A0) - A0*(np.ones_like(A0) + self.betas*self.gammas**(-1))), 0, 1)
                new_x0 = np.concatenate([A0, S0])

            if out:
                return new_x0 if self.batched else new_x0.flatten()
            else:
                self.x0 = new_x0 if self.batched else new_x0.flatten()

        
    def reset_currents(self, currents=None, out=False):
        """
        Reset natural currents.
        """
        if currents is not None:
            self.currents = currents if self.batched else currents.flatten()
            # Ensure proper broadcast dimension if batched
            if self.batched and self.currents.ndim == 1:
                self.currents = self.currents[:, np.newaxis]
            if out:
                return self.currents
        else:
            shape = (self.N, self.batch_size) if self.batched else (self.N,)
            self.currents = self.generate_distribution(shape, self.currents_mean, self.currents_std, self.currents_law, self.currents_clip_factor)
            if out:
                return self.currents

    def reset(self):
        """
        Reset dynamic state and optional model-specific fields.
        """
        if hasattr(self, "reset_K"):
            self.reset_K()
        if hasattr(self, "reset_x0"):
            self.reset_x0()
        if hasattr(self, "reset_currents"):
            self.reset_currents()

        self.t = None
        self.x = None
        self.signals = None
        
    def set_seed(self, seed=None):
        """
        Set NumPy random seed.
        """
        if seed is not None:
            self.seed = seed

        if self.seed is not None:
            np.random.seed(self.seed)
        else:
            np.random.seed(42)

    def add_unitary_noise(self):
        """
        Return centered unit-variance additive noise.
        Shape is (N, T) or (N, B, T) in batched mode.
        """
        shape = (self.N, self.batch_size, self.T) if getattr(self, 'batched', False) else (self.N, self.T)
        if self.state_type == "real":
            noise = np.random.normal(0, 1, shape)
        elif self.state_type == "complex":
            # Centered complex Gaussian noise with unit expected magnitude squared.
            noise = (np.random.normal(0, 1, shape) + 1j*np.random.normal(0, 1, shape)) / np.sqrt(2)
        elif self.state_type == "double_dim":
            # By default, inject noise only on the second component.
            noise_on_second = np.random.normal(0, 1, shape)
            no_noise_on_first = np.zeros_like(noise_on_second)
            noise = np.vstack((no_noise_on_first, noise_on_second))
        return noise

    # Local integrators
    def integrate_rks(self):
        """
        Integrate an SDE with a first-order stochastic Runge-Kutta scheme.
        """
        if self.noise_std is None or self.noise_std == 0:
            raise ValueError("RKS requires nonzero stochastic noise (noise_std > 0).")
        
        sqrtdt = np.sqrt(self.dt)
        x_vec = np.zeros((self.x0.shape[0], self.T), dtype=complex) if self.state_type == "complex" else np.zeros((self.x0.shape[0], self.T))
        x_vec[:, 0] = self.x0.flatten()
        t_vec = np.arange(0, self.T * self.dt, self.dt)
        S = np.sign(np.random.normal(0, 1, self.T))
        noise_series = self.add_unitary_noise()

        for i in range(self.T - 1):
            K1 = self.dt * self.dynamics(x_vec[..., i]) + self.noise_std * (noise_series[..., i] - S[i]) * sqrtdt
            K2 = self.dt * self.dynamics(x_vec[..., i] + K1) + self.noise_std * (noise_series[..., i] + S[i]) * sqrtdt
            x_vec[..., i + 1] = x_vec[..., i] + 0.5 * (K1 + K2)

        return t_vec, x_vec

    def integrate_eulerMaruyama(self):
        """
        Euler-Maruyama integrator.
        """
        if self.noise_std is None or self.noise_std == 0:
            raise ValueError("Euler-Maruyama requires nonzero stochastic noise (noise_std > 0).")
        sqrtdt = np.sqrt(self.dt)
        x_vec = np.zeros((self.x0.shape[0], self.T), dtype=complex) if self.state_type == "complex" else np.zeros((self.x0.shape[0], self.T))
        x_vec[:, 0] = self.x0.flatten()
        t_vec = np.arange(0, self.T * self.dt, self.dt)
        noise_series = self.add_unitary_noise()

        for i in range(self.T - 1):
            # Wiener increment with dW sampled from N(0, dt).
            wiener_process = self.noise_std * sqrtdt * noise_series[..., i]
            x_vec[..., i + 1] = x_vec[..., i] + self.dt * self.dynamics(x_vec[..., i]) + wiener_process

        return t_vec, x_vec

    def integrate_rk4(self):
        """
        Fixed-step fourth-order Runge-Kutta integrator.
        """
        x_shape = self.x0.shape
        x_vec = np.zeros(x_shape + (self.T,), dtype=complex) if self.state_type == "complex" else np.zeros(x_shape + (self.T,))
        x_vec[..., 0] = self.x0
        t_vec = np.arange(0, self.T * self.dt, self.dt)
        dt_div_2 = self.dt / 2
        dt_div_6 = self.dt / 6

        for i in range(self.T - 1):
            k1 = self.dynamics(x_vec[..., i])
            k2 = self.dynamics(x_vec[..., i] + dt_div_2 * k1)
            k3 = self.dynamics(x_vec[..., i] + dt_div_2 * k2)
            k4 = self.dynamics(x_vec[..., i] + self.dt * k3)
            x_vec[..., i + 1] = x_vec[..., i] + dt_div_6 * (k1 + 2 * k2 + 2 * k3 + k4)

        return t_vec, x_vec
    
    def integrate_rk45(self, rtol=1e-6, atol=1e-8, dt_init=None, dt_min=1e-12, dt_max=None, safety=0.9, max_rejects=50):
        """
        Adaptive RK4 via step-doubling error control.
        Returns (t_vec, x_vec) with adaptive time steps.
        """
        t0 = 0.0
        tf = float(self.t_final)
        dt = float(dt_init) if dt_init is not None else float(self.dt)
        dt_min = float(dt_min)
        dt_max = float(dt_max) if dt_max is not None else max(dt, 10.0 * self.dt)
        y0 = self.x0.astype(complex) if self.state_type == "complex" else self.x0.astype(float)

        t_list = [t0]
        y_list = [y0.copy()]
        t = t0
        y = y0.copy()

        def rk4_step(y, h):
            k1 = self.dynamics(y)
            k2 = self.dynamics(y + 0.5*h*k1)
            k3 = self.dynamics(y + 0.5*h*k2)
            k4 = self.dynamics(y + h*k3)
            y_next = y + (h/6.0)*(k1 + 2.0*k2 + 2.0*k3 + k4)
            return y_next

        while t < tf:
            if t + dt > tf:
                dt = tf - t
            rejects = 0
            while True:
                y_big = rk4_step(y, dt)
                y_half = rk4_step(y, dt*0.5)
                y_small = rk4_step(y_half, dt*0.5)
                err_vec = np.abs(y_small - y_big)
                scale = atol + rtol * np.maximum(np.abs(y_small), np.abs(y_big))
                scale[scale == 0] = atol
                err_norm = np.linalg.norm(err_vec/scale, ord=np.inf)

                if err_norm <= 1.0:
                    t += dt
                    y = y_small
                    t_list.append(t)
                    y_list.append(y.copy())
                    if err_norm == 0:
                        factor = 5.0
                    else:
                        factor = safety * err_norm ** (-0.25)
                    dt = min(dt * factor, dt_max)
                    break
                else:
                    factor = max(safety * err_norm ** (-0.25), 0.1)
                    dt = max(dt * factor, dt_min)
                    rejects += 1
                    if rejects > max_rejects:
                        raise RuntimeError(f"Time step too small or no convergence (t={t}, dt={dt}).")
                    
        t_vec = np.asarray(t_list)
        x_vec = np.stack(y_list, axis=-1)
        return t_vec, x_vec
    
    def integrate_rkf45(self, rtol=1e-6, atol=1e-8, dt_init=None, dt_min=1e-12, dt_max=None, safety=0.9, max_rejects=50):
        """
        Adaptive Runge-Kutta-Fehlberg (RKF45) integrator.
        """
        t0 = 0.0
        tf = float(self.t_final)
        dt = float(dt_init) if dt_init is not None else float(self.dt)
        dt_min = float(dt_min)
        dt_max = float(dt_max) if dt_max is not None else max(dt, 10.0 * self.dt)
        y0 = self.x0.astype(float)
        t_list = [t0]
        y_list = [y0.copy()]
        t = t0
        y = y0.copy()

        # Butcher tableau coefficients for RKF45.
        A = [0, 1/4, 3/8, 12/13, 1, 1/2]
        B = [[0],
             [1/4],
             [3/32, 9/32],
             [1932/2197, -7200/2197, 7296/2197],
             [439/216, -8, 3680/513, -845/4104],
             [-8/27, 2, -3544/2565, 1859/4104, -11/40]]
        C4 = [25/216, 0, 1408/2565, 2197/4104, -1/5, 0]
        C5 = [16/135, 0, 6656/12825, 28561/56430, -9/50, 2/55]

        def rkf45_step(y, h):
            k = [None] * 6
            k[0] = self.dynamics(y)
            for i in range(1, 6):
                k[i] = self.dynamics(y + h * sum(B[i][j] * k[j] for j in range(i)))
            y4 = y + h * sum(C4[i] * k[i] for i in range(6))
            y5 = y + h * sum(C5[i] * k[i] for i in range(6))
            return y4, y5

        while t < tf:
            if t + dt > tf:
                dt = tf - t
            rejects = 0
            while True:
                y4, y5 = rkf45_step(y, dt)
                err_vec = np.abs(y5 - y4)
                scale = atol + rtol * np.maximum(np.abs(y4), np.abs(y5))
                scale[scale == 0] = atol
                err_norm = np.linalg.norm(err_vec / scale, ord=np.inf)

                if err_norm <= 1.0:
                    t += dt
                    y = y5
                    t_list.append(t)
                    y_list.append(y.copy())
                    factor = safety * err_norm ** (-0.2) if err_norm > 0 else 5.0
                    dt = min(dt * factor, dt_max)
                    break
                else:
                    factor = max(safety * err_norm ** (-0.2), 0.1)
                    dt = max(dt * factor, dt_min)
                    rejects += 1
                    if rejects > max_rejects:
                        raise RuntimeError(f"Time step too small or no convergence (t={t}, dt={dt}).")

        t_vec = np.asarray(t_list)
        x_vec = np.stack(y_list, axis=-1)
        return t_vec, x_vec

    def integrate_euler(self):
        """
        Explicit Euler integrator for deterministic dynamics.
        """
        x_shape = self.x0.shape
        x_vec = np.zeros(x_shape + (self.T,), dtype=complex) if self.state_type == "complex" else np.zeros(x_shape + (self.T,))
        x_vec[..., 0] = self.x0
        t_vec = np.arange(0, self.T * self.dt, self.dt)

        for i in range(self.T - 1):
            x_vec[..., i + 1] = x_vec[..., i] + self.dt * self.dynamics(x_vec[..., i])

        return t_vec, x_vec
    
    def integrate_scipy(self, method="RK45"):
        """
        Integrate dynamics with scipy.integrate.solve_ivp.
        The method argument can be RK45, RK23, DOP853, Radau, BDF, or LSODA.
        """
        if getattr(self, 'batched', False):
            raise ValueError("scipy.solve_ivp does not support batched integration. Use a local method such as rk4.")
            
        t_span = (0, float(self.t_final))
        x0 = self.x0.flatten()

        if self.state_type == "complex":
            raise ValueError("scipy.solve_ivp does not directly support complex states.")

        adaptive_methods = {"RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"}

        def local_dynamics(t, x):
            return self.dynamics(x)

        if self.scipy_method in adaptive_methods:
            sol = solve_ivp(local_dynamics, t_span, x0, method=self.scipy_method, atol=self.atol, rtol=self.rtol, max_step=self.scipy_max_step)
            return sol.t, sol.y
        else:
            t_eval = np.arange(0, self.t_final, self.dt)
            sol = solve_ivp(local_dynamics, t_span, x0, method=method, t_eval=t_eval, atol=self.atol, rtol=self.rtol)
            return sol.t, sol.y
    
    def integrate(self, out=False):
        """
        Integrate trajectories using the configured solver.
        """
        self.T = int(self.t_final/self.dt)
        t_vec = np.arange(0, self.T*self.dt, self.dt)

        if self.x0 is None:
            self.reset_x0()
        if self.currents is None:
            try:
                self.reset_currents()
            except Exception:
                pass

        deterministic = (self.noise_std is None) or (self.noise_std == 0)
        x_vec = None

        if self.integrator == "scipy":
            if deterministic:
                t_vec, x_vec = self.integrate_scipy(method=self.scipy_method)
            else:
                raise ValueError("scipy.solve_ivp cannot integrate stochastic dynamics.")
            
        elif self.integrator.lower() in ["local", "manual"]:
            if deterministic:
                if self.method.lower() in ["rk", "rk4"]:
                    t_vec, x_vec = self.integrate_rk4()
                elif self.method.lower() in ["euler"]:
                    t_vec, x_vec = self.integrate_euler()
                elif self.method.lower() in ["rk45"]:
                    t_vec, x_vec = self.integrate_rk45(rtol=self.rtol, atol=self.atol, dt_init=self.dt)
                elif self.method.lower() in ["rkf", "rkf45"]:
                    t_vec, x_vec = self.integrate_rkf45(rtol=self.rtol, atol=self.atol, dt_init=self.dt)
                else:
                    raise ValueError(f"Local method '{self.method}' cannot integrate this deterministic dynamics.")
            else:
                if self.method.lower() in ["rk", "rks"]:
                    t_vec, x_vec = self.integrate_rks()
                elif self.method.lower() in ["euler", "em", "eulermaruyama", "euler_maruyama", "euler-maruyama"]:
                    t_vec, x_vec = self.integrate_eulerMaruyama()
                else:
                    raise ValueError(f"Local method '{self.method}' cannot integrate this stochastic dynamics.")
            
        else:
            raise ValueError(f"Unknown local integration method '{self.method}'.")
        
        self.T = int(self.t_final/self.dt) if t_vec.shape[0] == self.T else t_vec.shape[0]
        self.t, self.x = t_vec, x_vec
        if out:
            return t_vec, x_vec

    def get_full_window_signals(self):
        """
        Return the analysis time window from t_start to the end of simulation.
        """
        t_vec_threshold_bin = self.t < self.t_start
        t_start_step = np.where(t_vec_threshold_bin == False)[0][0]
        t_end_step = self.t.shape[0]

        return self.x[:, t_start_step:t_end_step]

    def update_signals(self, out=False):
        """
        Build the signal matrix used for FC and summary statistics.
        """
        if self.t is None or self.x is None:
            raise RuntimeError("Time series are not available. Call integrate() first.")

        signals = self.get_full_window_signals()
        self.stats_signals = signals

        if self.name.lower() in ["kuramoto", "kuramotosakaguchi"]:
            A = self.FC_method.lower() in ["coherence", "coherence", "phase_coherence", "phasecoherence"]
            B = self.FC_method.lower() in ["phase_precision", "phaseprecision"]
            C = self.FC_method.lower() in ["cos", "cosine", "cosine_difference", "cosine_diff", "cosinedifference"]
            if not (A or B or C):
                signals = np.sin(signals)

        self.signals = signals
        if out:
            return signals

    def compute_functional_connectivity(self):
        """
        Compute functional connectivity from the prepared signal matrix.
        """
        self.update_signals()

        if self.FC_method.lower() in ["cov", "covariance"]:
            return np.nan_to_num(self.compute_covariance_matrix(self.signals), nan=0.0)
        elif self.FC_method.lower() in ["cov2", "covariance2", "covariance_x2", "2cov", "2_cov", "2*cov"]: # Matches the analytical covariance scaling used in this project.
            return 2.0 * np.nan_to_num(self.compute_covariance_matrix(self.signals), nan=0.0)
        elif self.FC_method.lower() in ["corr", "correlation", "pearson", "corr"]:
            return np.nan_to_num(self.compute_correlation_matrix(self.signals), nan=1.0)
        elif self.FC_method.lower() in ["cos", "cosine", "cosine_difference", "cosine_diff", "cosinedifference"]:
            return np.nan_to_num(self.compute_cosine_difference_matrix(self.signals), nan=1.0)
        elif self.FC_method.lower() in ["precision", "correlation_inverse", "correlationinverse", "inversecorrelation", "inverse_correlation", "correlation_inverse"]:
            C = np.nan_to_num(self.compute_correlation_matrix(self.signals), nan=1.0)
            return np.linalg.inv(C)
        elif self.FC_method.lower() in ["coh", "coherence", "phasecoherence", "phase_coherence"]:
            return np.nan_to_num(self.compute_phase_coherence_matrix(self.signals), nan=1.0)
        elif self.FC_method.lower() in ["phase_precision", "phaseprecision", "coherence_precision", "coherenceprecision"]:
            P = np.nan_to_num(self.compute_phase_coherence_matrix(self.signals), nan=1.0)
            return np.linalg.inv(P)
        else:
            raise ValueError("Unknown functional connectivity method.")
    
    def dynamics(self, x):
        """
        Dynamics function implemented in subclasses.
        """
        raise NotImplementedError("dynamics must be implemented in subclasses.")

    
    def compute_order(self, troncon, schroder=False):
        """
        Compute Kuramoto order parameter over time.
        If schroder is True, use weighted order; otherwise use standard order.
        """
        if troncon is None or len(troncon) == 0:
            raise ValueError("x_samples is not defined or is empty.")

        if self.state_type == "real":
            phi = troncon
        elif self.state_type == "complex":
            phi = np.angle(troncon)
        elif self.state_type == "double_dim":
            r = troncon[:self.N, :]
            v = troncon[self.N:, :]
            phi = np.angle(r + 1j * v)
        else:
            raise ValueError(f"Unknown state_type: {self.state_type}")

        if schroder:
            return self._compute_order_weighted(phi)
        else:
            return self._compute_order_unweighted(phi)
    
    def extract_samples_for_stats(self, out=False):
        """
        Extract three temporal samples for statistics.
        Samples are global window, last quarter, and final time point.
        """
        if self.t is None or self.x is None:
            raise ValueError("Time series (self.t or self.x) are not defined.")

        signals = self.stats_signals
        rng = np.random.RandomState(self.seed)

        Tcut = signals.shape[1]
        n_total = max(1, int(np.ceil(self.stats_sample_perc * Tcut)))

        # 1) Uniform random indices over the full window.
        global_ids = rng.choice(np.arange(Tcut), size=min(n_total, Tcut), replace=False)
        global_ids = np.sort(global_ids).astype(int)

        # 2) Uniform random indices over the last quarter.
        q_range = np.arange((3 * Tcut) // 4, Tcut)
        n_q = max(1, int(np.ceil(self.stats_sample_perc * q_range.size)))
        q_ids = rng.choice(q_range, size=min(n_q, q_range.size), replace=False)
        q_ids = np.sort(q_ids).astype(int)

        # 3) Final time point.
        last_ids = np.array([Tcut - 1], dtype=int)

        sample_list = [signals[:, global_ids], signals[:, q_ids], signals[:, last_ids]]
        self.x_samples = sample_list
        if out:
            return sample_list

    def compute_stats(self, out=False):
        """
        Compute summary statistics from extracted samples.
        Includes mean and standard deviation of standard and weighted order.
        """
        
        if self.t is None or self.x is None:
            raise ValueError("Time series (self.t or self.x) are not defined.")

        stats = {}
        self.update_signals()
        self.extract_samples_for_stats()

        sample_names = ['g', 'q', 'l']

        for i, troncon in enumerate(self.x_samples):
            order = self.compute_order(troncon)
            new_order = self.compute_order(troncon, schroder=True)
            stats[f'order_{sample_names[i]}'] = np.mean(order)
            stats[f'nOrder_{sample_names[i]}'] = np.mean(new_order)
            stats[f"order_std_{sample_names[i]}"] = (0 if sample_names[i] == "l" else np.std(order))
            stats[f"nOrder_std_{sample_names[i]}"] = (0 if sample_names[i] == "l" else np.std(new_order))

        if out:
            return stats
        else:
            self.stats = stats


    def generate_FC(self, n_sims, show_progress=False, return_matrices=False, compute_stats=False):
        """
        Generate FC outputs over repeated simulations.
        Supports standard mode and mode with repeated initial conditions ("quenched" mode).
        """
        FC_sim_stack = []
        stats_out_stack = []
        
        calc_stats = compute_stats or getattr(self, 'stats', False)

        # Mode with repeated initial conditions.
        if getattr(self, 'n_omega', None) is not None and getattr(self, 'n_theta0', None) is not None:
            if getattr(self, 'omega_pool', None) is None or len(self.omega_pool) != self.n_omega:
                self.omega_pool = [self.generate_distribution(self.N, self.currents_mean, self.currents_std, self.currents_law, self.currents_clip_factor) for _ in range(self.n_omega)]
            
            iterator = range(self.n_omega)
            if show_progress:
                iterator = an.progress_bar(iterator, show_progress=True)

            for i_omega in iterator:
                self.currents = self.omega_pool[i_omega]
                
                theta_iterator = range(math.ceil(self.n_theta0 / self.batch_size) if getattr(self, 'batched', False) else self.n_theta0)
                for _ in theta_iterator:
                    self.reset_x0()
                    self.integrate() 
                    
                    if getattr(self, 'batched', False):
                        x_full = self.x
                        currents_full = self.currents
                        for b in range(x_full.shape[1]):
                            self.x = x_full[:, b, :]

                            # Keep safe indexing for scalar and batched current arrays.
                            if currents_full is not None:
                                if currents_full.ndim > 1:
                                    if currents_full.shape[1] == 1:
                                        self.currents = currents_full[:, 0]
                                    else:
                                        self.currents = currents_full[:, b]
                                else:
                                    self.currents = currents_full
                            else:
                                self.currents = currents_full
                                
                            FC_sim_stack.append(self.compute_functional_connectivity())
                            if calc_stats:
                                stats_out_stack.append(self.compute_stats(out=True))

                        self.x = x_full
                        self.currents = currents_full
                    else:
                        FC_sim_stack.append(self.compute_functional_connectivity())
                        
                        if calc_stats:
                            stats_out_stack.append(self.compute_stats(out=True))

        # Standard simulation mode.
        else:
            self.reset_currents()

            iterator = range(math.ceil(n_sims / self.batch_size) if getattr(self, 'batched', False) else n_sims)
            if show_progress:
                iterator = an.progress_bar(iterator, show_progress=True)

            for _ in iterator:
                self.reset_x0()
                if getattr(self, 'reset_currents_at_each_sim', False):
                    self.reset_currents()
                    
                self.integrate() 
                
                if getattr(self, 'batched', False):
                    x_full = self.x
                    currents_full = self.currents
                    for b in range(x_full.shape[1]):
                        self.x = x_full[:, b, :]

                        # Keep safe indexing for scalar and batched current arrays.
                        if currents_full is not None:
                            if currents_full.ndim > 1:
                                if currents_full.shape[1] == 1:
                                    self.currents = currents_full[:, 0]
                                else:
                                    self.currents = currents_full[:, b]
                            else:
                                self.currents = currents_full
                                
                        FC_sim_stack.append(self.compute_functional_connectivity())
                        if calc_stats:
                            stats_out_stack.append(self.compute_stats(out=True))

                    self.x = x_full
                    self.currents = currents_full
                    
                    # Stop once enough simulations were collected.
                    if len(FC_sim_stack) >= n_sims:
                        break
                else:
                    FC_sim_stack.append(self.compute_functional_connectivity())
    
                    if calc_stats:
                        stats_out_stack.append(self.compute_stats(out=True))
        
        # Output formatting.
        FC_out = np.asarray(FC_sim_stack) if return_matrices else np.mean(FC_sim_stack, axis=0)

        if calc_stats:
            return FC_out, stats_out_stack
        
        return FC_out
            
    def compute_cosine_difference_matrix(self, signals):
        """
        Compute mean cosine phase-difference matrix over time.
        """
        N, T = signals.shape
        ph = np.exp(1j * signals)
        M = (ph @ ph.conj().T) / T
        return M.real

    def compute_correlation_matrix(self, signals):
        """
        Compute Pearson correlation matrix from signals of shape (N, T).
        Handles zero-variance channels by keeping diagonal entries at 1.
        """
        N, T = signals.shape
        X = signals - signals.mean(axis=1, keepdims=True)
        std = X.std(axis=1, ddof=1, keepdims=True)
        std_safe = np.where(std > 0, std, 1.0)
        Xn = X / std_safe
        C = (Xn @ Xn.T) / (T - 1)
        zero_var = (std.squeeze(-1) == 0)
        if np.any(zero_var):
            C[zero_var, :] = 0
            C[:, zero_var] = 0
            idx = np.arange(N)
            C[idx[zero_var], idx[zero_var]] = 1.0
        return C

    def compute_covariance_matrix(self, signals):
        """ 
        Compute covariance matrix from signals of shape (N, T).
        """
        _, T = signals.shape
        if T < 2:
            return np.zeros((signals.shape[0], signals.shape[0]))
        X = signals - signals.mean(axis=1, keepdims=True)
        return (X @ X.T) / (T - 1)

    def compute_phase_coherence_matrix(self, phases):
        """
        Compute phase coherence matrix from phase signals in radians.
        """
        N, T = phases.shape
        C = np.cos(phases)
        S = np.sin(phases)
        Re = (C @ C.T + S @ S.T) / T
        Im = (S @ C.T - C @ S.T) / T
        coh = np.sqrt(np.clip(Re*Re + Im*Im, 0, None))
        return coh

    def _get_order_weights(self):
        """
        Return cached normalized positive weights from the leading eigenvector.
        """
        if getattr(self, "_order_weights", None) is not None:
            return self._order_weights
        
        K_mat = self.K.toarray() if sp.issparse(self.K) else self.K
        Ksym = np.abs(K_mat) + np.abs(K_mat.T)
        vals, vecs = np.linalg.eig(Ksym)
        idx = int(np.argmax(vals.real))
        w = np.abs(vecs[:, idx].real)
        w = w / (w.sum() + 1e-12)
        self._order_weights = w
        return self._order_weights

    def _compute_order_unweighted(self, troncon):
        """
        Compute standard Kuramoto order time series from angles of shape (N, T).
        """
        # Real-valued equivalent of complex order parameter formulation.
        C = np.cos(troncon).mean(axis=0)
        S = np.sin(troncon).mean(axis=0)
        return np.sqrt(C*C + S*S)

    def _compute_order_weighted(self, troncon):
        """
        Compute weighted Kuramoto order time series from angles of shape (N, T).
        """
        w = self._get_order_weights().reshape(-1, 1)  # (N,1)
        C = (w.squeeze(1)[:, None] * np.cos(troncon)).sum(axis=0)
        S = (w.squeeze(1)[:, None] * np.sin(troncon)).sum(axis=0)
        return np.sqrt(C*C + S*S)

# Activity models

class Kuramoto(Model):
    """
    Kuramoto model for coupled phase oscillators.
    """
    def __init__(self, params):
        super().__init__(params)
        self.name = "Kuramoto"
        self.reset_currents(self.currents)

    def dynamics(self, theta):
        """
        Vectorized Kuramoto dynamics.
        """
        A = np.cos(theta) * (self.K @ np.sin(theta))
        B = np.sin(theta) * (self.K @ np.cos(theta))
        dtheta_dt = (1.0/self.tau) * (self.currents + self.coupling/self.N * (A - B))
        return dtheta_dt


class KuramotoSakaguchi(Kuramoto):
    """
    Kuramoto-Sakaguchi model with a global, local or matrix phase lag parameter.
    """
    def __init__(self, params):
        super().__init__(params)
        self.name = "KuramotoSakaguchi"
        
        self.alpha = np.array(params["alpha"])
        cos_alpha = np.cos(self.alpha)
        sin_alpha = np.sin(self.alpha)
        
        if self.use_sparse:
            self.K_C = self.K.multiply(cos_alpha)
            self.K_S = self.K.multiply(sin_alpha)
        else:
            self.K_C = self.K * cos_alpha
            self.K_S = self.K * sin_alpha

    def dynamics(self, theta):
        """
        Vectorized Kuramoto-Sakaguchi dynamics compatible with matrix alpha.
        """
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)
        term1 = self.K_C @ sin_t + self.K_S @ cos_t
        term2 = self.K_C @ cos_t - self.K_S @ sin_t
        
        # Reconstruction de la dynamique : omega + (lambda/N) * [cos(theta)*term1 - sin(theta)*term2]
        dtheta_dt = (1 / self.tau) * (
            self.currents + (self.coupling / self.N) * (cos_t * term1 - sin_t * term2)
        )
    
        return dtheta_dt
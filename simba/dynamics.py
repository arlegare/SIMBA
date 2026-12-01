import math
import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from . import analysis as an

class Model:
    """
    Base class for network dynamics models.
    Provides shared parameters, deterministic and stochastic integrators,
    functional connectivity estimators, and summary statistics.
    """

    def __init__(self, params):
        self.name = "Model"
        self.seed = params.get("seed", None) 
        self.set_seed()

        self.coupling = params.get("coupling", None)
        self.dt = params['dt']
        self.atol = params.get("atol", 1e-8)
        self.rtol = params.get("rtol", 1e-6)
        self.K = np.array(params["K"], copy=True)
        self.N = self.K.shape[0]
        self.SC = self.K.copy()
 
        self.use_sparse = bool(params.get("use_sparse", False))
        if self.use_sparse:
            self.K = sp.csr_matrix(self.K)

        self.batch_size = int(params.get("batch_size", 1))
        self.batched = self.batch_size > 1

        self.state_type = "real"
        self.FC_method = params.get("FC_method", "correlation")
        self.t_final = float(params["t_final"])
        self.T = int(round(self.t_final / self.dt))
        self.tau = float(params.get("tau", 1.0))
        self.t_start = float(params.get("t_start", self.tau * 5.0))
        self.noise_std = params.get("noise_std", None)

        self.integrator = params.get("integrator", "scipy")
        self.scipy_method = params.get("scipy_method", "RK45")
        self.scipy_max_step = float(params.get("scipy_max_step", 5.0 * self.dt))
        self.method = params.get("method", "rk")

        self.compute_stats_flag = bool( params.get("compute_stats", params.get("stats", False)) )
        self.stats_sample_perc = float(params.get("stats_sample_perc", 0.1))
        self.stats_signals = None
        self.stats = None

        self.n_sims = int(params.get("n_sims", 1))
        self.n_omega = params.get("n_omega", None)
        self.n_theta0 = params.get("n_theta0", None)

        self.currents = params.get("currents", None)
        if self.currents is not None:
            self.currents = self.currents if self.batched else self.currents.flatten()
        self.currents_mean = float(params.get("currents_mean", 0.0))
        self.currents_std = float(params.get("currents_std", 0.0))
        self.currents_law = params.get('currents_law', 'normal')
        self.currents_clip_factor = params.get('currents_clip_factor', None)
        self.reset_currents_at_each_sim = bool(params.get("reset_currents_at_each_sim", True))

        self.x0 = params.get("x0", None)
        if self.x0 is not None:
            self.reset_x0(self.x0)
        self.x0_mean = float(params.get("x0_mean", 0.0))
        self.x0_std = float(params.get("x0_std", 0.0))
        self.x0_law = params.get("x0_law", "normal")
        self.x0_clip_factor = params.get('x0_clip_factor', None)

        self.IE_ratio = params.get("IE_ratio", 1)

        self.t = None
        self.x = None
        self.signals = None
        self.x_samples = None
        # self.stats_signals = None
        # self.stats = None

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
        Generate random values from the specified distribution law.
        If clip_factor is provided, apply symmetric clipping around the mean.
        """
        law_clean = str(law).lower()
        if law_clean == "normal":
            vals = np.random.normal(mean, std, shape)
        elif law_clean == "uniform":
            vals = np.random.uniform(mean - std, mean + std, shape)
        elif law_clean == "cauchy":
            vals = np.random.standard_cauchy(shape) * std + mean
        elif law_clean == "dirac":
            vals = np.ones(shape, dtype=float) * mean
        else:
            raise ValueError(f"Unknown distribution law: {law}")

        if clip_factor is not None:
            cutoff = float(clip_factor) * std
            vals = np.clip(vals, mean - cutoff, mean + cutoff)

        return vals
    
    def reset_x0(self, x0=None, out=False):
        """
        Reset initial conditions according to state_type rules.
        Supports real, complex, and two-component states in scalar or batched mode.
        """
        if x0 is not None:
            arr = np.asarray(x0)
            if self.batched:
                if arr.ndim == 1:
                    arr = np.tile(arr[:, np.newaxis], (1, self.batch_size))
                new_x0 = arr
            else:
                new_x0 = arr.flatten()
            if out:
                return new_x0
            self.x0 = new_x0
            return

        shape = (self.N, self.batch_size) if self.batched else (self.N,)

        if self.state_type == "real":
            new_x0 = self.generate_distribution(
                shape, self.x0_mean, self.x0_std, self.x0_law, self.x0_clip_factor
            )
            if self.name.lower() in ["firing_rate_u", "firing_rate_u_fast"]:
                new_x0 = np.clip(new_x0, -1.0, 1.0)

        elif self.state_type == "complex":
            theta = np.random.uniform(0.0, 2.0 * np.pi, shape)
            radius = np.random.normal(self.x0_mean, self.x0_std, shape)
            new_x0 = radius * (np.cos(theta) + 1j * np.sin(theta))

        elif self.state_type == "double_dim" and self.name.lower() == "mpr":
            r0 = np.abs(self.generate_distribution(shape, self.x0_mean, self.x0_std, self.x0_law, self.x0_clip_factor))
            v0 = -self.currents_std / (np.pi * np.maximum(r0, 1e-12))
            new_x0 = np.vstack((r0, v0))

        elif self.state_type == "double_dim" and self.name.lower() == "painchaud":
            if (
                getattr(self, "alphas", None) is None
                or getattr(self, "betas", None) is None
                or getattr(self, "gammas", None) is None
            ):
                self.reset_currents()
            A0 = np.clip(np.abs(self.generate_distribution(shape, self.x0_mean, self.x0_std, self.x0_law, self.x0_clip_factor)), 0.0,1.0)
            S0 = np.clip(np.abs(np.ones_like(A0) - A0 * (np.ones_like(A0) + self.betas * (self.gammas ** (-1)))), 0.0,1.0)
            new_x0 = np.concatenate([A0, S0], axis=0)
        else:
            raise ValueError(f"Unsupported state_type '{self.state_type}' for model '{self.name}'.")

        res = new_x0 if self.batched else new_x0.flatten()
        if out:
            return res
        self.x0 = res

        
    def reset_currents(self, currents=None, out=False):
        """
        Reset natural frequencies or external currents.
        """
        if currents is not None:
            arr = np.asarray(currents)
            if self.batched:
                if arr.ndim == 1:
                    arr = arr[:, np.newaxis]
                self.currents = arr
            else:
                self.currents = arr.flatten()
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
        Return centered unit-variance additive Gaussian noise.
        Output shape is (N, T) or (N, B, T) in batched mode (doubled along axis 0 for double_dim).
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
        else:
            raise ValueError(f"Unknown state_type: {self.state_type}")
        return noise

    # Local integrators
    def integrate_rks(self):
        """
        Integrate an additive-noise SDE using the two-stage stochastic Runge-Kutta
        scheme (Honeycutt, Phys. Rev. A 45, 600, 1992).
        Supports both scalar and batched state shapes.
        """
        if self.noise_std is None or self.noise_std == 0:
            raise ValueError("RKS requires nonzero stochastic noise (noise_std > 0).")
        
        sqrtdt = np.sqrt(self.dt)
        x_shape = self.x0.shape
        dtype = complex if self.state_type == "complex" else float
        x_vec = np.zeros(x_shape + (self.T,), dtype=dtype)
        x_vec[..., 0] = self.x0
        t_vec = np.arange(self.T, dtype=float) * self.dt

        noise_series = self.add_unitary_noise()
        S = np.random.choice([-1.0, 1.0], size=noise_series.shape)

        for i in range(self.T - 1):
            xi_i = noise_series[..., i]
            s_i = S[..., i]
            k1 = (self.dt * self.dynamics(x_vec[..., i])+ self.noise_std * (xi_i - s_i) * sqrtdt )
            k2 = (self.dt * self.dynamics(x_vec[..., i] + k1) + self.noise_std * (xi_i + s_i) * sqrtdt )
            x_vec[..., i + 1] = x_vec[..., i] + 0.5 * (k1 + k2)

        return t_vec, x_vec

    def integrate_eulerMaruyama(self):
        """
        Explicit Euler-Maruyama integrator for stochastic differential equations.
        Supports both scalar and batched state shapes.
        """
        if self.noise_std is None or self.noise_std == 0:
            raise ValueError(
                "Euler-Maruyama requires nonzero stochastic noise (noise_std > 0)."
            )

        sqrtdt = np.sqrt(self.dt)
        x_shape = self.x0.shape
        dtype = complex if self.state_type == "complex" else float
        x_vec = np.zeros(x_shape + (self.T,), dtype=dtype)
        x_vec[..., 0] = self.x0
        t_vec = np.arange(self.T, dtype=float) * self.dt
        noise_series = self.add_unitary_noise()

        for i in range(self.T - 1):
            wiener_increment = self.noise_std * sqrtdt * noise_series[..., i]
            x_vec[..., i + 1] = (x_vec[..., i] + self.dt * self.dynamics(x_vec[..., i]) + wiener_increment)

        return t_vec, x_vec

    def integrate_rk4(self):
        """
        Fixed-step fourth-order Runge-Kutta integrator.
        Supports both scalar (N,) and batched (N, B) state arrays.
        """
        x_shape = self.x0.shape
        dtype = complex if self.state_type == "complex" else float
        x_vec = np.zeros(x_shape + (self.T,), dtype=dtype)
        x_vec[..., 0] = self.x0
        t_vec = np.arange(self.T, dtype=float) * self.dt
        dt_div_2 = 0.5 * self.dt
        dt_div_6 = self.dt / 6.0

        for i in range(self.T - 1):
            y_i = x_vec[..., i]
            k1 = self.dynamics(y_i)
            k2 = self.dynamics(y_i + dt_div_2 * k1)
            k3 = self.dynamics(y_i + dt_div_2 * k2)
            k4 = self.dynamics(y_i + self.dt * k3)
            x_vec[..., i + 1] = y_i + dt_div_6 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        return t_vec, x_vec
    
    def integrate_rk45(
        self,
        rtol=1e-6,
        atol=1e-8,
        dt_init=None,
        dt_min=1e-12,
        dt_max=None,
        safety=0.9,
        max_rejects=50,
    ):
        """
        Adaptive fourth-order Runge-Kutta integrator using step-doubling error control
        and fifth-order local Richardson extrapolation.
        """
        t0 = 0.0
        tf = float(self.t_final)
        dt = float(dt_init) if dt_init is not None else float(self.dt)
        dt_min = float(dt_min)
        dt_max = float(dt_max) if dt_max is not None else max(dt, 10.0 * self.dt)
        dtype = complex if self.state_type == "complex" else float
        y0 = self.x0.astype(dtype)

        t_list = [t0]
        y_list = [y0.copy()]
        t = t0
        y = y0.copy()

        def rk4_step(state, h):
            k1 = self.dynamics(state)
            k2 = self.dynamics(state + 0.5 * h * k1)
            k3 = self.dynamics(state + 0.5 * h * k2)
            k4 = self.dynamics(state + h * k3)
            return state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        while t < tf:
            if t + dt > tf:
                dt = tf - t
            rejects = 0
            while True:
                y_big = rk4_step(y, dt)
                y_half = rk4_step(y, 0.5 * dt)
                y_small = rk4_step(y_half, 0.5 * dt)

                # Local truncation error estimate for step-doubling on 4th-order RK
                err_vec = np.abs(y_small - y_big) / 15.0
                scale = atol + rtol * np.maximum(np.abs(y_small), np.abs(y_big))
                scale = np.where(scale == 0.0, atol, scale)
                err_norm = float(np.max(err_vec / scale))

                if err_norm <= 1.0:
                    t += dt
                    y = y_small + (y_small - y_big) / 15.0
                    t_list.append(t)
                    y_list.append(y.copy())
                    factor = 5.0 if err_norm == 0.0 else safety * (err_norm ** (-0.2))
                    dt = min(dt * factor, dt_max)
                    break
                else:
                    factor = max(safety * (err_norm ** (-0.2)), 0.1)
                    dt = max(dt * factor, dt_min)
                    rejects += 1
                    if rejects > max_rejects:
                        raise RuntimeError(f"Time step too small or no convergence (t={t}, dt={dt}).")

        t_vec = np.asarray(t_list, dtype=float)
        x_vec = np.stack(y_list, axis=-1)
        return t_vec, x_vec

    def integrate_rkf45(
        self,
        rtol=1e-6,
        atol=1e-8,
        dt_init=None,
        dt_min=1e-12,
        dt_max=None,
        safety=0.9,
        max_rejects=50,
    ):
        """
        Adaptive Runge-Kutta-Fehlberg 4(5) integrator.
        """
        t0 = 0.0
        tf = float(self.t_final)
        dt = float(dt_init) if dt_init is not None else float(self.dt)
        dt_min = float(dt_min)
        dt_max = float(dt_max) if dt_max is not None else max(dt, 10.0 * self.dt)
        dtype = complex if self.state_type == "complex" else float
        y0 = self.x0.astype(dtype)

        t_list = [t0]
        y_list = [y0.copy()]
        t = t0
        y = y0.copy()

        # Butcher tableau coefficients for RKF45
        B = [
            [0.0],
            [1.0 / 4.0],
            [3.0 / 32.0, 9.0 / 32.0],
            [1932.0 / 2197.0, -7200.0 / 2197.0, 7296.0 / 2197.0],
            [439.0 / 216.0, -8.0, 3680.0 / 513.0, -845.0 / 4104.0],
            [-8.0 / 27.0, 2.0, -3544.0 / 2565.0, 1859.0 / 4104.0, -11.0 / 40.0],
        ]
        C4 = [25.0 / 216.0, 0.0, 1408.0 / 2565.0, 2197.0 / 4104.0, -1.0 / 5.0, 0.0]
        C5 = [
            16.0 / 135.0,
            0.0,
            6656.0 / 12825.0,
            28561.0 / 56430.0,
            -9.0 / 50.0,
            2.0 / 55.0,
        ]

        def rkf45_step(state, h):
            k = [None] * 6
            k[0] = self.dynamics(state)
            for idx in range(1, 6):
                k[idx] = self.dynamics(state + h * sum(B[idx][j] * k[j] for j in range(idx)))
            y4 = state + h * sum(C4[idx] * k[idx] for idx in range(6))
            y5 = state + h * sum(C5[idx] * k[idx] for idx in range(6))
            return y4, y5

        while t < tf:
            if t + dt > tf:
                dt = tf - t
            rejects = 0
            while True:
                y4, y5 = rkf45_step(y, dt)
                err_vec = np.abs(y5 - y4)
                scale = atol + rtol * np.maximum(np.abs(y4), np.abs(y5))
                scale = np.where(scale == 0.0, atol, scale)
                err_norm = float(np.max(err_vec / scale))

                if err_norm <= 1.0:
                    t += dt
                    y = y5
                    t_list.append(t)
                    y_list.append(y.copy())
                    factor = safety * (err_norm ** (-0.2)) if err_norm > 0.0 else 5.0
                    dt = min(dt * factor, dt_max)
                    break
                else:
                    factor = max(safety * (err_norm ** (-0.2)), 0.1)
                    dt = max(dt * factor, dt_min)
                    rejects += 1
                    if rejects > max_rejects:
                        raise RuntimeError(f"Time step too small or no convergence (t={t}, dt={dt}).")

        t_vec = np.asarray(t_list, dtype=float)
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
    
    def integrate_scipy(self, method=None):
        """
        Integrate deterministic dynamics using scipy.integrate.solve_ivp.
        Supported methods: RK45, RK23, DOP853, Radau, BDF, LSODA.
        """
        if getattr(self, "batched", False):
            raise ValueError(
                "scipy.solve_ivp does not support batched integration. Use a local solver such as RK4."
            )

        if self.state_type == "complex":
            raise ValueError("scipy.solve_ivp does not directly support complex states.")

        solver_method = method if method is not None else self.scipy_method
        valid_methods = {"RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"}
        if solver_method not in valid_methods:
            raise ValueError(
                f"Unknown scipy_method '{solver_method}'. Choose from {sorted(valid_methods)}."
            )

        t_eval = np.arange(self.T, dtype=float) * self.dt
        t_span = (0.0, float(t_eval[-1]) if t_eval.size > 0 else float(self.t_final))
        x0 = self.x0.flatten()

        def local_dynamics(_t, x):
            return self.dynamics(x)

        sol = solve_ivp(
            local_dynamics,
            t_span,
            x0,
            method=solver_method,
            t_eval=t_eval,
            atol=self.atol,
            rtol=self.rtol,
            max_step=self.scipy_max_step,
        )
        if not sol.success:
            raise RuntimeError(f"scipy.solve_ivp failed: {sol.message}")
        return sol.t, sol.y
    
    def integrate(self, out=False):
        """
        Integrate trajectories using the configured solver.
        """
        self.T = int(round(self.t_final / self.dt))
        t_vec = np.arange(self.T, dtype=float) * self.dt

        if self.x0 is None:
            self.reset_x0()
        if self.currents is None:
            try:
                self.reset_currents()
            except Exception:
                pass

        deterministic = (self.noise_std is None) or (self.noise_std == 0)
        x_vec = None

        if self.integrator.lower() == "scipy":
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
                    t_vec, x_vec = self.integrate_rk45(
                        rtol=self.rtol, atol=self.atol, dt_init=self.dt)
                elif self.method.lower() in ["rkf", "rkf45"]:
                    t_vec, x_vec = self.integrate_rkf45(
                        rtol=self.rtol, atol=self.atol, dt_init=self.dt)
                else:
                    raise ValueError(
                        f"Local method '{self.method}' cannot integrate deterministic dynamics.")
            else:
                if self.method.lower() in ["rk", "rks"]:
                    t_vec, x_vec = self.integrate_rks()
                elif self.method.lower() in [
                    "euler",
                    "em",
                    "eulermaruyama",
                    "euler_maruyama",
                    "euler-maruyama",
                ]:
                    t_vec, x_vec = self.integrate_eulerMaruyama()
                else:
                    raise ValueError(f"Local method '{self.method}' cannot integrate stochastic dynamics.")
        else:
            raise ValueError(f"Unknown integrator '{self.integrator}'.")

        self.T = int(t_vec.shape[0])
        self.t, self.x = t_vec, x_vec
        if out:
            return t_vec, x_vec

    def get_full_window_signals(self):
        """
        Return the analysis time window from t_start to the end of simulation.
        """
        t_start_step = int(np.searchsorted(self.t, self.t_start, side="left"))
        return self.x[..., t_start_step:]

    def update_signals(self, out=False):
        """
        Build the signal matrix used for functional connectivity and summary statistics.
        """
        if self.t is None or self.x is None:
            raise RuntimeError("Time series are not available. Call integrate() first.")

        signals = self.get_full_window_signals()
        self.stats_signals = signals

        if self.name.lower() in ["kuramoto", "kuramotosakaguchi"]:
            fc_key = self.FC_method.lower()
            is_coherence = fc_key in [
                "coh",
                "coherence",
                "phase_coherence",
                "phasecoherence",
            ]
            is_phase_prec = fc_key in [
                "phase_precision",
                "phaseprecision",
                "coherence_precision",
                "coherenceprecision",
            ]
            is_cosine = fc_key in [
                "cos",
                "cosine",
                "cosine_difference",
                "cosine_diff",
                "cosinedifference",
            ]
            if not (is_coherence or is_phase_prec or is_cosine):
                signals = np.sin(signals)

        self.signals = signals
        if out:
            return signals

    def compute_functional_connectivity(self):
        """
        Compute the functional connectivity matrix from the prepared signal matrix.
        """
        self.update_signals()
        fc_key = self.FC_method.lower()

        if fc_key in ["cov", "covariance"]:
            return np.nan_to_num(self.compute_covariance_matrix(self.signals), nan=0.0)
        elif fc_key in [
            "cov2",
            "covariance2",
            "covariance_x2",
            "2cov",
            "2_cov",
            "2*cov",
        ]:
            return 2.0 * np.nan_to_num(self.compute_covariance_matrix(self.signals), nan=0.0)
        elif fc_key in ["corr", "correlation", "pearson"]:
            return np.nan_to_num(self.compute_correlation_matrix(self.signals), nan=1.0)
        elif fc_key in [
            "cos",
            "cosine",
            "cosine_difference",
            "cosine_diff",
            "cosinedifference",
        ]:
            return np.nan_to_num(self.compute_cosine_difference_matrix(self.signals), nan=1.0)
        elif fc_key in [
            "precision",
            "correlation_inverse",
            "correlationinverse",
            "inversecorrelation",
            "inverse_correlation",
        ]:
            C = np.nan_to_num(self.compute_correlation_matrix(self.signals), nan=1.0)
            try:
                return np.linalg.inv(C)
            except np.linalg.LinAlgError:
                return np.linalg.pinv(C)
        elif fc_key in ["coh", "coherence", "phasecoherence", "phase_coherence"]:
            return np.nan_to_num(self.compute_phase_coherence_matrix(self.signals), nan=1.0)
        elif fc_key in [
            "phase_precision",
            "phaseprecision",
            "coherence_precision",
            "coherenceprecision",
        ]:
            P = np.nan_to_num(self.compute_phase_coherence_matrix(self.signals), nan=1.0)
            try:
                return np.linalg.inv(P)
            except np.linalg.LinAlgError:
                return np.linalg.pinv(P)
        else:
            raise ValueError(f"Unknown functional connectivity method: {self.FC_method}")
    
    def dynamics(self, x):
        """
        Evaluate the right-hand side of the dynamical system (implemented in subclasses).
        """
        raise NotImplementedError("dynamics() must be implemented in subclasses.")


    # Order parameter and summary statistics    
    def compute_order(self, segment, schroder=False):
        """
        Compute Kuramoto order parameter over time.
        If schroder is True, use weighted order; otherwise use standard order.
        """
        if segment is None or len(segment) == 0:
            raise ValueError("Phase segment is not defined or is empty.")

        if self.state_type == "real":
            phi = segment
        elif self.state_type == "complex":
            phi = np.angle(segment)
        elif self.state_type == "double_dim":
            r = segment[: self.N, :]
            v = segment[self.N :, :]
            phi = np.angle(r + 1j * v)
        else:
            raise ValueError(f"Unknown state_type: {self.state_type}")

        if schroder:
            return self._compute_order_weighted(phi)
        return self._compute_order_unweighted(phi)
    
    def extract_samples_for_stats(self, out=False):
        """
        Extract three temporal samples for summary statistics.
        global window ('g'), last quarter ('q'), and final time point ('l').
        """
        if self.t is None or self.x is None:
            raise ValueError("Time series (self.t or self.x) are not defined.")

        if self.stats_signals is None:
            self.update_signals()
        signals = self.stats_signals
        rng = np.random.RandomState(self.seed)

        Tcut = signals.shape[-1]
        n_total = max(1, int(np.ceil(self.stats_sample_perc * Tcut)))

        # 1) Uniform random indices over the full analysis window
        global_ids = rng.choice(
            np.arange(Tcut), size=min(n_total, Tcut), replace=False
        )
        global_ids = np.sort(global_ids).astype(int)

        # 2) Uniform random indices over the last quarter
        q_range = np.arange((3 * Tcut) // 4, Tcut)
        n_q = max(1, int(np.ceil(self.stats_sample_perc * q_range.size)))
        q_ids = rng.choice(q_range, size=min(n_q, q_range.size), replace=False)
        q_ids = np.sort(q_ids).astype(int)

        # 3) Final time point
        last_ids = np.array([Tcut - 1], dtype=int)

        sample_list = [
            signals[..., global_ids],
            signals[..., q_ids],
            signals[..., last_ids],
        ]
        self.x_samples = sample_list
        if out:
            return sample_list

    def compute_stats(self, out=False):
        """
        Compute summary statistics from extracted samples, including
        mean and standard deviation of unweighted and weighted Kuramoto order parameters.
        """
        
        if self.t is None or self.x is None:
            raise ValueError("Time series (self.t or self.x) are not defined.")

        stats = {}
        if self.stats_signals is None:
            self.update_signals()
        self.extract_samples_for_stats()

        sample_names = ['g', 'q', 'l']

        for i, segment in enumerate(self.x_samples):
            order = self.compute_order(segment)
            weighted_order = self.compute_order(segment, schroder=True)
            stats[f"order_{sample_names[i]}"] = float(np.mean(order))
            stats[f"nOrder_{sample_names[i]}"] = float(np.mean(weighted_order))
            stats[f"order_std_{sample_names[i]}"] = (0.0 if sample_names[i] == "l" else float(np.std(order)))
            stats[f"nOrder_std_{sample_names[i]}"] = (0.0 if sample_names[i] == "l" else float(np.std(weighted_order)))

        if out:
            return stats
        self.stats = stats

    def generate_FC(self, n_sims, show_progress=False, return_matrices=False, compute_stats=False):
        """
        Generate FC outputs over repeated simulations.
        Supports standard ensemble-averaged mode and mode with repeated initial conditions ("quenched" mode).
        """
        FC_sim_stack = []
        stats_out_stack = []
        
        calc_stats = (self.compute_stats_flag if compute_stats is None else bool(compute_stats))

        # 1) Mode with repeated initial conditions per quenched frequency realization
        if (getattr(self, "n_omega", None) is not None and getattr(self, "n_theta0", None) is not None):
            if (getattr(self, "omega_pool", None) is None or len(self.omega_pool) != self.n_omega):
                self.omega_pool = [
                    self.generate_distribution(
                        self.N,
                        self.currents_mean,
                        self.currents_std,
                        self.currents_law,
                        self.currents_clip_factor,
                    )
                    for _ in range(self.n_omega)
                ]

            iterator = range(self.n_omega)
            if show_progress:
                iterator = an.progress_bar(iterator, show_progress=True)

            for i_omega in iterator:
                self.reset_currents(self.omega_pool[i_omega])
                target_count = (i_omega + 1) * int(self.n_theta0)

                theta_steps = (math.ceil(self.n_theta0 / self.batch_size) if getattr(self, "batched", False) else int(self.n_theta0))
                for _ in range(theta_steps):
                    self.reset_x0()
                    self.integrate()

                    if getattr(self, "batched", False):
                        x_full = self.x
                        currents_full = self.currents
                        for b in range(x_full.shape[1]):
                            self.x = x_full[:, b, :]
                            if currents_full is not None and currents_full.ndim > 1:
                                self.currents = (currents_full[:, 0] if currents_full.shape[1] == 1 else currents_full[:, b])
                            else:
                                self.currents = currents_full

                            FC_sim_stack.append(self.compute_functional_connectivity())
                            if calc_stats:
                                stats_out_stack.append(self.compute_stats(out=True))

                            if len(FC_sim_stack) >= target_count:
                                break

                        self.x = x_full
                        self.currents = currents_full
                        if len(FC_sim_stack) >= target_count:
                            break
                    else:
                        FC_sim_stack.append(self.compute_functional_connectivity())
                        if calc_stats:
                            stats_out_stack.append(self.compute_stats(out=True))

        # Standard simulation mode.
        else:
            if not getattr(self, 'reset_currents_at_each_sim', False) and self.currents is None:
                self.reset_currents()

            n_batches = (math.ceil(n_sims / self.batch_size) if getattr(self, "batched", False) else int(n_sims))
            iterator = range(n_batches)
            if show_progress:
                iterator = an.progress_bar(iterator, show_progress=True)

            for _ in iterator:
                if getattr(self, "reset_currents_at_each_sim", False):
                    self.reset_currents()
                self.reset_x0()

                self.integrate()

                if getattr(self, "batched", False):
                    x_full = self.x
                    currents_full = self.currents
                    for b in range(x_full.shape[1]):
                        self.x = x_full[:, b, :]
                        if currents_full is not None and currents_full.ndim > 1:
                            self.currents = ( currents_full[:, 0] if currents_full.shape[1] == 1 else currents_full[:, b])
                        else:
                            self.currents = currents_full

                        FC_sim_stack.append(self.compute_functional_connectivity())
                        if calc_stats:
                            stats_out_stack.append(self.compute_stats(out=True))

                        if len(FC_sim_stack) >= n_sims:
                            break

                    self.x = x_full
                    self.currents = currents_full

                    if len(FC_sim_stack) >= n_sims:
                        break
                else:
                    FC_sim_stack.append(self.compute_functional_connectivity())
                    if calc_stats:
                        stats_out_stack.append(self.compute_stats(out=True))

        FC_out = (np.asarray(FC_sim_stack, dtype=float) if return_matrices else np.mean(FC_sim_stack, axis=0))

        if calc_stats:
            return FC_out, stats_out_stack

        return FC_out
            
    def compute_cosine_difference_matrix(self, signals):
        """
        Compute the time-averaged cosine phase-difference matrix:
        C_{jk} = (1 / T) * sum_t cos(theta_j(t) - theta_k(t)).
        """
        N, T = signals.shape
        if T == 0:
            return np.eye(N)
        ph = np.exp(1j * signals)
        M = (ph @ ph.conj().T) / float(T)
        return M.real

    def compute_correlation_matrix(self, signals):
        """
        Compute the Pearson correlation matrix from signals of shape (N, T).
        Zero-variance channels are assigned unit self-correlation and zero cross-correlation.
        """
        N, T = signals.shape
        if T < 2:
            return np.eye(N)
        X = signals - signals.mean(axis=1, keepdims=True)
        std = X.std(axis=1, ddof=1, keepdims=True)
        std_safe = np.where(std > 0.0, std, 1.0)
        Xn = X / std_safe
        C = (Xn @ Xn.T) / float(T - 1)
        zero_var = std.squeeze(-1) == 0.0
        if np.any(zero_var):
            C[zero_var, :] = 0.0
            C[:, zero_var] = 0.0
            idx = np.arange(N)
            C[idx[zero_var], idx[zero_var]] = 1.0
        return C

    def compute_covariance_matrix(self, signals):
        """ 
        Compute the sample covariance matrix from signals of shape (N, T).
        """
        N, T = signals.shape
        if T < 2:
            return np.zeros((N, N), dtype=float)
        X = signals - signals.mean(axis=1, keepdims=True)
        return (X @ X.T) / float(T - 1)

    def compute_phase_coherence_matrix(self, phases):
        """
        Compute the pairwise phase coherence matrix from phase signals in radians.
        """
        N, T = phases.shape
        if T == 0:
            return np.eye(N)
        C = np.cos(phases)
        S = np.sin(phases)
        Re = (C @ C.T + S @ S.T) / float(T)
        Im = (S @ C.T - C @ S.T) / float(T)
        coh = np.sqrt(np.clip(Re * Re + Im * Im, 0.0, None))
        return coh

    def _get_order_weights(self):
        """
        Return cached normalized non-negative weights from the leading eigenvector
        of the symmetrized structural matrix |K| + |K^T|.
        """
        if getattr(self, "_order_weights", None) is not None:
            return self._order_weights

        K_mat = self.K.toarray() if sp.issparse(self.K) else self.K
        Ksym = np.abs(K_mat) + np.abs(K_mat.T)
        vals, vecs = np.linalg.eigh(Ksym)
        idx = int(np.argmax(vals))
        w = np.abs(vecs[:, idx])
        w = w / (w.sum() + 1e-12)
        self._order_weights = w
        return self._order_weights

    def _compute_order_unweighted(self, segment):
        """
        Compute the standard Kuramoto order parameter time series from phase angles of shape (N, T).
        """
        C = np.cos(segment).mean(axis=0)
        S = np.sin(segment).mean(axis=0)
        return np.sqrt(C * C + S * S)

    def _compute_order_weighted(self, segment):
        """
        Compute the eigenvector-weighted Kuramoto order parameter time series from phase angles of shape (N, T).
        """
        w = self._get_order_weights().reshape(-1, 1)
        C = (w * np.cos(segment)).sum(axis=0)
        S = (w * np.sin(segment)).sum(axis=0)
        return np.sqrt(C * C + S * S)

# Activity models

class Kuramoto(Model):
    """
    Kuramoto model for coupled phase oscillators:
    dtheta_j / dt = (1 / tau) * [omega_j + (coupling / N) * sum_l K_{jl} sin(theta_l - theta_j)].
    """

    def __init__(self, params):
        super().__init__(params)
        self.name = "Kuramoto"
        self.reset_currents(self.currents)

    def dynamics(self, theta):
        """
        Vectorized Kuramoto phase dynamics using the trigonometric identity
        sin(theta_l - theta_j) = cos(theta_j) sin(theta_l) - sin(theta_j) cos(theta_l).
        """
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)
        A = cos_t * (self.K @ sin_t)
        B = sin_t * (self.K @ cos_t)
        dtheta_dt = (1.0 / self.tau) * (self.currents + (self.coupling / self.N) * (A - B))
        return dtheta_dt


class KuramotoSakaguchi(Kuramoto):
    """
    Kuramoto-Sakaguchi model with a global, local, or pairwise phase-lag parameter alpha.
    """
    def __init__(self, params):
        super().__init__(params)
        self.name = "KuramotoSakaguchi"
        
        self.alpha = np.asarray(params["alpha"], dtype=float)
        cos_alpha = np.cos(self.alpha)
        sin_alpha = np.sin(self.alpha)
        
        if self.use_sparse:
            self.K_C = sp.csr_matrix(self.K.multiply(cos_alpha))
            self.K_S = sp.csr_matrix(self.K.multiply(sin_alpha))
        else:
            self.K_C = self.K * cos_alpha
            self.K_S = self.K * sin_alpha


    def dynamics(self, theta):
        """
        Vectorized Kuramoto-Sakaguchi dynamics compatible with scalar, vector, or matrix alpha:
        dtheta_j / dt = (1 / tau) * [omega_j + (coupling / N) * (cos(theta_j) * term1_j - sin(theta_j) * term2_j)].
        """
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)
        term1 = self.K_C @ sin_t + self.K_S @ cos_t
        term2 = self.K_C @ cos_t - self.K_S @ sin_t

        dtheta_dt = (1.0 / self.tau) * (self.currents + (self.coupling / self.N) * (cos_t * term1 - sin_t * term2))
        return dtheta_dt
import os
import sys

# Allow importing the 'simba' package from the parent directory
sys.path.append(os.path.abspath(os.path.join("..")))

import networkx as nx
import numpy as np
import scipy as sp
import scipy.stats as stats
from scipy.linalg import norm
from scipy.signal import savgol_filter
import simba.functions_FC as fc


def _zero_diag_copy(K: np.ndarray) -> np.ndarray:
    """
    Return a float copy of the square matrix K with its main diagonal set to zero.
    Prevents in-place mutation of caller arrays and enforces the loopless convention K_{jj} = 0.
    """
    K_clean = np.array(K, dtype=float, copy=True)
    if K_clean.ndim != 2 or K_clean.shape[0] != K_clean.shape[1]:
        raise ValueError("Connectivity matrix K must be square (2D).")
    np.fill_diagonal(K_clean, 0.0)
    return K_clean


def _K_tilde(K: np.ndarray) -> np.ndarray:
    """
    Compute the off-diagonal common-input matrix:
        \\widetilde{K} = off(K K^T) = K K^T - diag(K K^T).

    The diagonal is subtracted because C_{jj} = 1 by construction and the
    perturbative expansion carries the off-diagonal projector (1 - \\delta_{jk}).
    """
    KKT = K @ K.T
    return KKT - np.diag(np.diag(KKT))

def theoretical_correlation_cauchy(K: np.ndarray, coupling: float, gamma: float) -> np.ndarray:
    """
    Second-order persistent ensemble-averaged correlation matrix prediction \\hat{\\mathcal{C}}
    for Cauchy-Lorentz distributed natural frequencies with dispersion gamma,
    evaluated at extensive coupling strength `coupling` (\\lambda = N * \\hat{\\lambda}).
    See main paper (Légaré et al. 2026) for the derivation of the analytical expansion.
    """
    K_clean = _zero_diag_copy(K)
    N = K_clean.shape[0]
    x = float(coupling) / (float(N) * float(gamma))
    K2 = K_clean @ K_clean
    order_2_chains = K2 + K2.T
    order_2_chains_off = order_2_chains - np.diag(np.diag(order_2_chains))

    C_analytical = (
        np.eye(N)
        + (x / 4.0) * (K_clean + K_clean.T)
        + (1.0 / 8.0) * (x ** 2) * _K_tilde(K_clean)
        + (1.0 / 16.0) * (x ** 2) * order_2_chains_off
    )
    return C_analytical


def x_star_unconstrained(K):
    """
    Optimal effective coupling x* that minimises the relative Frobenius distance
    d(K, Ĉ). Extracted analytically by solving the exact cubic derivative of the 
    Frobenius optimization landscape (using the 1/4 factor for 2nd order).
    """
    K2 = K @ K
    K3 = K2 @ K
    K4 = K3 @ K

    tr_K3 = float(np.trace(K3))
    tr_K4 = float(np.trace(K4))
    norm_K2 = float(np.sum(K ** 2))
    diag_K2_norm2 = float(np.sum(np.diag(K2) ** 2))

    # Coefficients of the derivative: a*x^3 + b*x^2 + c*x + d = 0
    a = 0.25 * (tr_K4 - diag_K2_norm2)
    b = 0.75 * tr_K3
    c = 0.5 * norm_K2 - 1.0 * tr_K3
    d = -1.0 * norm_K2

    if norm_K2 <= 1e-12:
        return 0.0
    if a <= 1e-12:
        # Degenerate case \widetilde{K} = 0 : g(\Lambda) = (\Lambda/2 - 1)^2 ||K||_F^2
        return 2.0

    roots = np.roots([a, b, c, d])
    real_roots = np.real(roots[np.abs(np.imag(roots)) < 1e-7])
    pos_roots = real_roots[real_roots > 0]

    if len(pos_roots) == 0:
        return 0.0

    # Choosing the positive root that minimizes the quartic polynomial g(\Lambda)
    g_vals = (
        0.25 * a * (pos_roots ** 4)
        + (b / 3.0) * (pos_roots ** 3)
        + 0.5 * c * (pos_roots ** 2)
        + d * pos_roots
        + norm_K2
    )
    x_star = float(pos_roots[int(np.argmin(g_vals))])
    return x_star

def lambda_star_unconstrained(K: np.ndarray, gamma: float) -> float:
    """
    Optimal extensive coupling \\lambda^* = N * \\gamma * x^* mapped from the optimal
    dimensionless parameter x^*.
    """
    x_star = x_star_unconstrained(K)
    return float(x_star * float(gamma) * K.shape[0])


def optimal_to_critical_coupling_ratio(K: np.ndarray, gamma: float = 1.0, method: str = "spectral") -> float:
    """
    Compute the dimensionless ratio \\hat{\\lambda}^* / \\hat{\\lambda}_c = \\lambda^* / \\lambda_c
    between the optimal second-order alignment coupling and the global critical coupling.
    """
    lam_star = lambda_star_unconstrained(K, gamma)
    lam_c = compute_critical_coupling_cauchy(K, gamma, method=method)
    if not np.isfinite(lam_c) or lam_c <= 0.0:
        return np.nan
    return float(lam_star / lam_c)

def error_lower_bound(K: np.ndarray) -> float:
    """
    Analytical second-order lower bound d_min on the relative Frobenius structure-correlation
    distance, evaluated at the unconstrained optimum x^* (returns d_min in [0, 1]).
    """
    K_clean = _zero_diag_copy(K)
    norm_K = float(np.linalg.norm(K_clean, ord="fro"))
    if norm_K <= 1e-12:
        return 1.0

    x = x_star_unconstrained(K_clean)
    reconstruction = (x / 2.0 - 1.0) * K_clean + ((x ** 2) / 4.0) * _K_tilde(K_clean)
    d_min = float(np.linalg.norm(reconstruction, ord="fro")) / norm_K
    return float(d_min)

def relative_frobenius_distance(K: np.ndarray, C1: np.ndarray, C2: np.ndarray = None) -> float:
    """
    Compute the relative Frobenius distance on off-diagonal elements, normalized by ||off(K)||_F.
    - If C2 is None: returns the structure-correlation distance d(K, C1).
    - If C2 is provided: returns the prediction error d(C1, C2) normalized by ||off(K)||_F.
    """
    mask = ~np.eye(K.shape[0], dtype=bool)
    norm_K = float(np.linalg.norm(K[mask]))

    if norm_K < 1e-12:
        return 1.0

    target = K if C2 is None else C2
    dist = float(np.linalg.norm(C1[mask] - target[mask]))
    return float(dist / norm_K)

def run_analysis_sweep_SCFC(K: np.ndarray, couplings: np.ndarray, gamma: float, triu: bool = False):
    """
    Sweep across extensive coupling values and evaluate the analytical SC-FC alignment
    metrics (relative Frobenius distance, Pearson correlation, and off-diagonal cosine similarity).
    """
    K_clean = _zero_diag_copy(K)
    N = K_clean.shape[0]

    results_dist = []
    results_cosine = []
    results_pearson = []
    C_pred_stack = np.zeros((N, N, len(couplings)), dtype=float)

    for i, g in enumerate(couplings):
        C_pred = theoretical_correlation_cauchy(K_clean, float(g), float(gamma))
        C_pred_stack[:, :, i] = C_pred

        sim_cos = fc.cosine_similarity_offdiag(K_clean, C_pred)
        sim_dist = relative_frobenius_distance(K_clean, C_pred)
        sim_pearson = fc.pearson_correlation(
            K_clean, C_pred, triu=triu, subtract_diag=True
        )

        results_dist.append(sim_dist)
        results_cosine.append(sim_cos)
        results_pearson.append(sim_pearson)

    stats_stack = [results_dist, results_pearson, results_cosine]
    return stats_stack, C_pred_stack


def compute_critical_coupling_cauchy(K: np.ndarray, gamma: float, method: str = "spectral") -> float:
    """
    Compute the theoretical extensive critical coupling (\\lambda_c = N * \\hat{\\lambda}_c)
    for the synchronization transition of the Kuramoto model with Cauchy-Lorentz
    distributed natural frequencies of dispersion `gamma`.
    """
    K_clean = _zero_diag_copy(K)
    N = K_clean.shape[0]

    if method == "homogeneous":  # Kuramoto (1984)
        degrees = np.sum(K_clean, axis=1)
        k_mean = float(np.mean(degrees))
        if k_mean <= 0.0:
            return np.inf
        return float((2.0 * gamma / k_mean) * N)

    elif method == "degree":  # Ichinomiya (2004)
        degrees = np.sum(K_clean, axis=1)
        k_mean = float(np.mean(degrees))
        k2_mean = float(np.mean(degrees ** 2))
        if k2_mean <= 0.0:
            return np.inf
        return float((2.0 * gamma * (k_mean / k2_mean)) * N)

    elif method == "spectral":  # Restrepo, Ott & Hunt (2005)
        if np.allclose(K_clean, K_clean.T):
            eigenvalues = np.linalg.eigvalsh(K_clean)
            lambda_max = float(np.max(eigenvalues))
        else:
            eigenvalues = np.linalg.eigvals(K_clean)
            lambda_max = float(np.max(np.real(eigenvalues)))
        if lambda_max <= 0.0:
            return np.inf
        return float((2.0 * gamma / lambda_max) * N)

    elif method == "non_backtracking":
        degrees = np.sum(K_clean, axis=1)
        D = np.diag(degrees)
        I = np.eye(N)

        top = np.hstack((K_clean, I - D))
        bottom = np.hstack((I, np.zeros((N, N))))
        M = np.vstack((top, bottom))

        eigenvalues = np.linalg.eigvals(M)
        lambda_nb = float(np.max(np.real(eigenvalues)))

        if lambda_nb <= 0.0:
            return np.inf
        return float((2.0 * gamma / lambda_nb) * N)

    else:
        raise ValueError(
            "Unknown method. Choose 'homogeneous', 'degree', 'spectral', or 'non_backtracking'."
        )

def calculate_local_capture_coupling(K: np.ndarray, gamma: float) -> dict:
    """
    Compute the local capture coupling for proto-clusters identified via an iterative
    s-core decomposition of the weighted graph.
    Returns a dictionary with the global capture coupling, the leading proto-cluster
    capture coupling, and the number of identified proto-clusters.
    """
    K_clean = _zero_diag_copy(K)
    N_nodes = K_clean.shape[0]

    # Mean node strength (weighted degree)
    strengths = np.sum(K_clean, axis=1)
    k_mean = float(np.mean(strengths))

    if k_mean <= 0.0:
        return {"lambda_cap_global": np.nan, "lambda_cap_lead": np.nan, "n_clusters": 0}

    # Continuous local cohesion threshold
    s_th = k_mean / 2.0

    # Iterative peeling algorithm to extract the s-core
    active_nodes = np.ones(N_nodes, dtype=bool)
    while True:
        sub_K = K_clean[active_nodes][:, active_nodes]
        sub_strengths = np.sum(sub_K, axis=1)

        to_remove = sub_strengths <= s_th
        if not np.any(to_remove):
            break

        active_indices = np.where(active_nodes)[0]
        active_nodes[active_indices[to_remove]] = False

    if not np.any(active_nodes):
        return {"lambda_cap_global": np.nan, "lambda_cap_lead": np.nan, "n_clusters": 0}

    # Connected components of the extracted s-core
    core_indices = np.where(active_nodes)[0]
    K_core = K_clean[np.ix_(core_indices, core_indices)]
    G_core = nx.from_numpy_array(K_core)
    proto_clusters = list(nx.connected_components(G_core))

    cluster_lambdas = []
    for cluster_local_indices in proto_clusters:
        cluster_local_list = list(cluster_local_indices)
        K_cluster = K_core[np.ix_(cluster_local_list, cluster_local_list)]

        # Intra-cluster weighted degree
        d_j_C = np.sum(K_cluster, axis=1)
        valid_nodes = d_j_C > 0.0
        if np.any(valid_nodes):
            lambda_sum = np.sum((gamma * N_nodes) / d_j_C[valid_nodes])
            cluster_lambdas.append(float(lambda_sum / np.sum(valid_nodes)))

    if not cluster_lambdas:
        return {"lambda_cap_global": np.nan, "lambda_cap_lead": np.nan, "n_clusters": 0}

    lambda_cap_lead = min(cluster_lambdas)

    # Global average over the entire s-core
    d_j_C_global = np.sum(K_core, axis=1)
    valid_global = d_j_C_global > 0.0
    lambda_global_sum = np.sum((gamma * N_nodes) / d_j_C_global[valid_global])
    lambda_cap_global = float(lambda_global_sum / np.sum(valid_global))

    return {
        "lambda_cap_global": lambda_cap_global,
        "lambda_cap_lead": lambda_cap_lead,
        "n_clusters": len(proto_clusters),
    }


def theoretical_max_cosine_similarity(K: np.ndarray) -> float:
    """
    Analytical second-order upper bound r_max (or r_*) on the off-diagonal cosine
    similarity between a symmetric loopless matrix K and the second-order correlation
    prediction \\hat{\\mathcal{C}}, evaluated at x^*.
    """
    K_clean = _zero_diag_copy(K)
    x = x_star_unconstrained(K_clean)
    if x <= 0.0:
        return 0.0

    K2 = K_clean @ K_clean
    K3 = K2 @ K_clean
    K4 = K3 @ K_clean

    tr_K3 = float(np.trace(K3))
    tr_K4 = float(np.trace(K4))
    norm_K2 = float(np.sum(K_clean ** 2))
    diag_K2_norm2 = float(np.sum(np.diag(K2) ** 2))
    norm_K_tilde2 = max(0.0, tr_K4 - diag_K2_norm2)

    numerator = (x / 2.0) * norm_K2 + (0.25 * (x ** 2)) * tr_K3

    norm_C_hat2 = (
        (0.25 * (x ** 2)) * norm_K2
        + (0.25 * (x ** 3)) * tr_K3
        + ((1.0 / 16.0) * (x ** 4)) * norm_K_tilde2
    )

    if norm_C_hat2 <= 1e-12 or norm_K2 <= 1e-12:
        return 0.0

    denominator = np.sqrt(norm_K2) * np.sqrt(norm_C_hat2)
    return float(numerator / denominator)


def structural_truncation_ratio(K: np.ndarray) -> float:
    """
    Compute the structural truncation ratio \\tau_{>2}, quantifying the fraction
    of spectrally normalized matrix-power Frobenius norms carried by walks of length n >= 3.
    """
    K_clean = _zero_diag_copy(K)
    N = K_clean.shape[0]

    eigenvalues = np.linalg.eigvals(K_clean)
    spectral_radius = float(np.max(np.abs(eigenvalues)))

    if spectral_radius > 1e-12:
        K_normed = K_clean / spectral_radius
    else:
        return 0.0

    norm_sum_all = 0.0
    norm_sum_higher = 0.0
    Kn = np.copy(K_normed)

    for n in range(1, N + 1):
        current_norm = float(np.linalg.norm(Kn, "fro"))
        norm_sum_all += current_norm

        if n >= 3:
            norm_sum_higher += current_norm

        if n < N:
            Kn = Kn @ K_normed

    if norm_sum_all <= 1e-12:
        return 0.0

    return float(norm_sum_higher / norm_sum_all)


def fast_structural_truncation_ratio(K: np.ndarray) -> float:
    """
    Spectral evaluation of the structural truncation ratio \\tau_{>2} for symmetric matrices.
    Exploits the identity ||K^n||_F = sqrt(sum_i lambda_i^{2n}) to reduce complexity
    from O(N^4) to O(N^3).
    """
    K_clean = _zero_diag_copy(K)
    N = K_clean.shape[0]

    eigenvalues = np.linalg.eigvalsh(K_clean)
    spectral_radius = float(np.max(np.abs(eigenvalues)))

    if spectral_radius < 1e-12:
        return 0.0

    evals_norm = eigenvalues / spectral_radius

    norm_sum_all = 0.0
    norm_sum_higher = 0.0

    for n in range(1, N + 1):
        current_norm = float(np.sqrt(np.sum(evals_norm ** (2 * n))))
        norm_sum_all += current_norm

        if n >= 3:
            norm_sum_higher += current_norm

    if norm_sum_all <= 1e-12:
        return 0.0

    return float(norm_sum_higher / norm_sum_all)


def cubic_nonbacktracking_truncation_ratio(K: np.ndarray) -> float:
    """
    Compute the third-order non-backtracking truncation ratio \\eta_3(K) in [0, 1)
    evaluated at the critical spectral scale \\Lambda_c = 2 / \\rho(K), using the exact
    matrix form of \\mathcal{C}^{[3]} derived in Section 3 of the SM.
    """
    B1 = _zero_diag_copy(K)
    eigenvalues = np.linalg.eigvalsh(B1)
    rho = float(np.max(np.abs(eigenvalues)))
    if rho <= 1e-12:
        return 0.0

    # Persistent matrix basis at orders r = 1, 2, 3
    K2 = B1 @ B1
    diag_K2 = np.diag(np.diag(K2))
    B2 = K2 - diag_K2

    K3 = K2 @ B1
    B3 = K3 - (B1 @ diag_K2) - (diag_K2 @ B1)
    np.fill_diagonal(B3, 0.0)

    # Frobenius norms weighted at the critical scale (\\Lambda_c / 2)^r = \\rho(K)^{-r}
    w1 = float(np.linalg.norm(B1, "fro")) / rho
    w2 = float(np.linalg.norm(B2, "fro")) / (rho ** 2)
    w3 = float(np.linalg.norm(B3, "fro")) / (rho ** 3)

    denom = w1 + w2 + w3
    if denom <= 1e-12:
        return 0.0

    return float(w3 / denom)

def extract_parabolic_minimum(row: np.ndarray, x_values: np.ndarray) -> float:
    """
    Extract the sub-grid abscissa of the minimum of a 1D profile `row` over `x_values`
    using three-point parabolic interpolation around the discrete argmin.
    """
    row_arr = np.asarray(row, dtype=float)
    x_arr = np.asarray(x_values, dtype=float)
    idx_min = int(np.argmin(row_arr))

    if 0 < idx_min < len(x_arr) - 1:
        ya, yb, yc = row_arr[idx_min - 1], row_arr[idx_min], row_arr[idx_min + 1]
        da = ya - yb
        dc = yc - yb
        xc_p = x_arr[idx_min + 1] - x_arr[idx_min]
        xa_p = x_arr[idx_min - 1] - x_arr[idx_min]

        # For x_a' < 0 < x_c' and da, dc >= 0, denom_par > 0 guarantees upward concavity
        denom_par = da * xc_p - dc * xa_p
        numer_par = da * (xc_p ** 2) - dc * (xa_p ** 2)
        if denom_par > 1e-12:
            delta = 0.5 * numer_par / denom_par
            return float(
                np.clip(x_arr[idx_min] + delta, x_arr[idx_min - 1], x_arr[idx_min + 1])
            )

    return float(x_arr[idx_min])

def extract_minima(
    heatmap_matrix: np.ndarray,
    lambda_vals: np.ndarray,
    window_len: int = 5,
    poly_order: int = 2) -> np.ndarray:
    """
    Apply Savitzky-Golay smoothing along each row of `heatmap_matrix` and extract
    the sub-grid optimal coupling via three-point parabolic interpolation.
    """
    heatmap_arr = np.asarray(heatmap_matrix, dtype=float)
    lambda_arr = np.asarray(lambda_vals, dtype=float)
    is_2d_lambda = lambda_arr.ndim == 2

    n_cols = heatmap_arr.shape[1]
    eff_window = min(int(window_len), n_cols)
    if eff_window % 2 == 0:
        eff_window = max(1, eff_window - 1)

    minima_axis = []
    for i in range(heatmap_arr.shape[0]):
        if eff_window > poly_order and eff_window >= 3:
            row_smooth = savgol_filter(
                heatmap_arr[i, :], window_length=eff_window, polyorder=int(poly_order)
            )
        else:
            row_smooth = heatmap_arr[i, :]
        x_values = lambda_arr[i, :] if is_2d_lambda else lambda_arr
        minima_axis.append(extract_parabolic_minimum(row_smooth, x_values))

    return np.asarray(minima_axis, dtype=float)


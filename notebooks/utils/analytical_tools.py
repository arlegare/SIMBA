
import sys
import os
sys.path.append(os.path.abspath(os.path.join('..'))) # Add the parent directory to sys.path to allow importing the 'simba' package
import numpy as np
import simba.functions_FC as fc
from scipy.linalg import norm
import scipy as sp
import scipy.stats as stats
from scipy.signal import savgol_filter
import networkx as nx


def _K_tilde(K: np.ndarray) -> np.ndarray:
    """
    K̃ = KK^T - diag(KK^T)

    The off-diagonal part of KK^T that enters the ensemble-averaged FC prediction.
    The diagonal is subtracted because C_{jj} = 1 by construction and the
    perturbative expansion carries the anti-Kronecker factor \delta_{jk} which
    suppresses the diagonal of KK^T from the FC prediction.
    """
    KKT = K @ K.T
    return KKT - np.diag(np.diag(KKT))

def theoretical_correlation_cauchy(K, coupling, gamma):
    """
    Ensemble-averaged prediction under the IPA.
    """
    N = K.shape[0]
    x = coupling / (N * gamma)
    order_2_matrix_form = (K @ K + (K @ K).T)
    C_analytical = np.eye(N) + (x/4.0)*(K + K.T) + (1/8)*(x**2)*_K_tilde(K) + (1/16)*(x**2)*(order_2_matrix_form - np.diag(np.diag(order_2_matrix_form)))
    return C_analytical

def theoretical_correlation_cauchy_upa(K, coupling, gamma):
    """
    Ensemble-averaged prediction under the UPA.
    """
    N = K.shape[0]
    x = coupling / (N * gamma)
    
    order_2_matrix_form = (K @ K + (K @ K).T)
    
    C_analytical_upa = np.eye(N) + (x / 4.0) * (K + K.T) \
        + (x**2 / 32.0) * _K_tilde(K) \
        + (x**2 / 32.0) * (order_2_matrix_form - np.diag(np.diag(order_2_matrix_form)))
        
    return C_analytical_upa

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

    if a <= 1e-12:
        return 0.0

    # Utilisation du solveur de racines de numpy pour contourner 
    # l'instabilité de sélection de branche du 'casus irreducibilis' de Cardan
    roots = np.roots([a, b, c, d])
    
    # Isoler les racines strictement réelles (avec une tolérance numérique)
    real_roots = np.real(roots[np.abs(np.imag(roots)) < 1e-7])
    
    # Garder les racines positives (la physique l'exige)
    pos_roots = real_roots[real_roots >= 0]
    
    if len(pos_roots) == 0:
        return 0.0

    # Minimum global garanti d'être la plus grande racine réelle positive.
    x_star = float(np.max(pos_roots))
    
    return x_star


def lambda_star_unconstrained(K, gamma):
    """
    Optimal coupling λ* mapping back from the optimal effective parameter x*.
    """
    x_star = x_star_unconstrained(K)
    return x_star * gamma * K.shape[0]

def error_lower_bound(K):
    """
    Minimal relative Frobenius reconstruction error d_min evaluated at the 
    analytical minimum x*. Returns d_min ∈ [0, 1].
    """
    x = x_star_unconstrained(K)
    
    # Définition de K_tilde : K^2 avec restriction diagonale nulle
    K_tilde = K @ K
    np.fill_diagonal(K_tilde, 0.0)
    
    # Combinaison linéaire des matrices selon la pondération analytique
    reconstruction = (x / 2.0 - 1.0) * K + (x**2 / 4.0) * K_tilde
    
    norm_K = np.linalg.norm(K, ord='fro')
    
    if norm_K <= 1e-12:
        return 1.0
        
    d_min = np.linalg.norm(reconstruction, ord='fro') / norm_K
    return float(d_min)

def relative_frobenius_distance(K, C1, C2=None):
    """
    Computes the relative Frobenius distance on off-diagonal elements,
    normalized by ||K||_F.
    If C2 is None, computes reconstruction error d(K, C1).
    If C2 is provided, computes prediction error d(C1, C2).
    """
    mask = ~np.eye(K.shape[0], dtype=bool)
    norm_K = float(np.linalg.norm(K[mask]))
    
    if norm_K < 1e-12:
        return 1.0
    
    target = K if C2 is None else C2
    dist = np.linalg.norm(C1[mask] - target[mask])
    return float(dist / norm_K)

def run_analysis_sweep_SCFC(K, couplings, gamma, triu=False):
    """
    Sweeps the coupling values and compares the structure to the predicted FC.
    """
    N = K.shape[0]

    results_dist = []
    results_cosine = []
    results_pearson = []
    C_pred_stack = np.zeros((N, N, len(couplings)))

    for i, g in enumerate(couplings):
        C_pred = theoretical_correlation_cauchy(K, g, gamma)
        C_pred_stack[:, :, i] = C_pred

        sim_cos = fc.cosine_similarity_offdiag(K, C_pred)
        sim_dist = relative_frobenius_distance(K, C_pred)
        sim_pearson = fc.pearson_correlation(K, C_pred)
        
        results_dist.append(sim_dist)
        results_cosine.append(sim_cos)
        results_pearson.append(sim_pearson)

    stats_stack = [results_dist, results_pearson, results_cosine]

    return stats_stack, C_pred_stack


def compute_critical_coupling_cauchy(K, gamma, method='spectral'):
    """
    Computes the theoretical critical coupling (\lambda_c) for the transition
    to synchronization (Kuramoto model, Cauchy-Lorentz distribution).
    """
    N = K.shape[0]
    
    if method == 'homogeneous':
        degrees = np.sum(K, axis=1)
        k_mean = np.mean(degrees)
        if k_mean == 0:
            return np.inf
        return (2 * gamma / k_mean) * N
        
    elif method == 'degree':
        degrees = np.sum(K, axis=1)
        k_mean = np.mean(degrees)
        k2_mean = np.mean(degrees**2)
        if k2_mean == 0:
            return np.inf
        return (2 * gamma * (k_mean / k2_mean)) * N
        
    elif method == 'spectral':
        eigenvalues = np.linalg.eigvalsh(K)
        lambda_max = np.max(eigenvalues)
        if lambda_max <= 0:
            return np.inf 
        return (2 * gamma / lambda_max) * N
        
    elif method == 'non_backtracking':
        degrees = np.sum(K, axis=1)
        D = np.diag(degrees)
        I = np.eye(N)
        
        top = np.hstack((K, I - D))
        bottom = np.hstack((I, np.zeros((N, N))))
        M = np.vstack((top, bottom))
        
        eigenvalues = np.linalg.eigvals(M)
        lambda_NB = np.max(np.real(eigenvalues))
        
        if lambda_NB <= 0:
            return np.inf
        return (2 * gamma / lambda_NB) * N
    
    else:
        raise ValueError("Unknown method. Choose 'homogeneous', 'degree', 'spectral', or 'non_backtracking'.")


def calculate_local_capture_coupling(K: np.ndarray, gamma: float) -> dict:
    """
    Calculates the local capture coupling for each proto-cluster.
    Relies on an s-core decomposition of the weighted graph to identify proto-clusters.
    Returns a dictionary containing the global capture coupling, the leading proto-cluster's capture coupling, and the number of proto-clusters identified.
    """

    # Élimination stricte des auto-boucles
    np.fill_diagonal(K, 0.0)
    N_nodes = K.shape[0]

    # Calcul de la force moyenne (degré pondéré)
    strengths = np.sum(K, axis=1)
    k_mean = np.mean(strengths)
    
    if k_mean == 0:
        return {"lambda_cap_global": np.nan, "lambda_cap_lead": np.nan, "n_clusters": 0}

    # Seuil continu de cohésion locale
    s_th = k_mean / 2.0

    # Algorithme itératif d'élagage (peeling) pour l'extraction du s-core
    active_nodes = np.ones(N_nodes, dtype=bool)
    while True:
        # Évaluation des forces résiduelles dans le sous-graphe actif
        sub_K = K[active_nodes][:, active_nodes]
        sub_strengths = np.sum(sub_K, axis=1)
        
        to_remove = sub_strengths <= s_th
        if not np.any(to_remove):
            break
            
        # Mise à jour du masque booléen global
        active_indices = np.where(active_nodes)[0]
        active_nodes[active_indices[to_remove]] = False

    if not np.any(active_nodes):
        return {"lambda_cap_global": np.nan, "lambda_cap_lead": np.nan, "n_clusters": 0}

    # Extraction des composantes connexes du s-core
    core_indices = np.where(active_nodes)[0]
    K_core = K[core_indices][:, core_indices]
    G_core = nx.from_numpy_array(K_core)
    proto_clusters = list(nx.connected_components(G_core))
    
    cluster_lambdas = []
    
    for cluster_local_indices in proto_clusters:
        cluster_local_list = list(cluster_local_indices)
        K_cluster = K_core[np.ix_(cluster_local_list, cluster_local_list)]
        
        # Le degré intra-cluster doit évaluer les poids continus
        d_j_C = np.sum(K_cluster, axis=1)
        
        # Filtrage strict des noeuds isolés numériquement
        valid_nodes = d_j_C > 0
        if np.any(valid_nodes):
            lambda_sum = np.sum((gamma * N_nodes) / d_j_C[valid_nodes])
            cluster_lambdas.append(float(lambda_sum / np.sum(valid_nodes)))

    if not cluster_lambdas:
        return {"lambda_cap_global": np.nan, "lambda_cap_lead": np.nan, "n_clusters": 0}

    lambda_cap_lead = min(cluster_lambdas)
    
    # Calcul de l'espérance globale sur l'entièreté du s-core
    d_j_C_global = np.sum(K_core, axis=1)
    valid_global = d_j_C_global > 0
    lambda_global_sum = np.sum((gamma * N_nodes) / d_j_C_global[valid_global])
    lambda_cap_global = float(lambda_global_sum / np.sum(valid_global))

    return {
        "lambda_cap_global": lambda_cap_global,
        "lambda_cap_lead": lambda_cap_lead,
        "n_clusters": len(proto_clusters)
    }

def theoretical_max_cosine_similarity(K):
    """
    Analytical maximum cosine similarity r_max between K and the optimal 
    2nd-order IPA prediction Ĉ. Evaluated with exact prefactors.
    """
    x = x_star_unconstrained(K)
    if x <= 0.0:
        return 0.0
        
    K2 = K @ K
    K3 = K2 @ K
    K4 = K3 @ K

    tr_K3 = float(np.trace(K3))
    tr_K4 = float(np.trace(K4))
    norm_K2 = float(np.sum(K ** 2))
    diag_K2_norm2 = float(np.sum(np.diag(K2) ** 2))
    norm_K_tilde2 = tr_K4 - diag_K2_norm2
    
    numerator = (x / 2.0) * norm_K2 + (0.25 * (x ** 2)) * tr_K3
    
    norm_C_hat2 = (0.25 * (x ** 2)) * norm_K2 \
                + (0.25 * (x ** 3)) * tr_K3 \
                + ((1.0 / 16.0) * (x ** 4)) * norm_K_tilde2
                
    if norm_C_hat2 <= 1e-12 or norm_K2 <= 1e-12:
        return 0.0
        
    denominator = np.sqrt(norm_K2) * np.sqrt(norm_C_hat2)
    
    return float(numerator / denominator)

def structural_truncation_ratio(K: np.ndarray) -> float:
    """
    Computes the structural truncation ratio \tau_{>2}.
    Quantifies the proportion of dynamic flux passing through paths of length n >= 3,
    which escape the 2nd-order perturbative prediction.
    The matrix is spectrally normalized to stabilize the asymptotic evaluation.
    """
    N = K.shape[0]
    
    # Évaluation du rayon spectral pour la normalisation
    eigenvalues = np.linalg.eigvals(K)
    spectral_radius = np.max(np.abs(eigenvalues))
    
    if spectral_radius > 1e-12:
        K_tilde = K / spectral_radius
    else:
        K_tilde = np.copy(K)
        
    norm_sum_all = 0.0
    norm_sum_higher = 0.0
    
    Kn = np.copy(K_tilde)
    
    for n in range(1, N + 1):
        current_norm = float(np.linalg.norm(Kn, 'fro'))
        norm_sum_all += current_norm
        
        if n >= 3:
            norm_sum_higher += current_norm
            
        if n < N:
            Kn = Kn @ K_tilde
            
    if norm_sum_all <= 1e-12:
        return 0.0
        
    return float(norm_sum_higher / norm_sum_all)

def fast_structural_truncation_ratio(K: np.ndarray) -> float:
    """
    Optimized spectral version of the structural truncation ratio \tau_{>2}.
    Exploits the analytical identity ||K^n||_F = sqrt(sum(lambda_i^(2n))) for symmetric matrices, reducing complexity from O(N^4) to O(N^3).
    """

    N = K.shape[0]
    
    # Extraction du spectre (eigvalsh est optimisé pour les matrices symétriques)
    eigenvalues = np.linalg.eigvalsh(K)
    spectral_radius = np.max(np.abs(eigenvalues))
    
    if spectral_radius < 1e-12:
        return 0.0
        
    evals_norm = eigenvalues / spectral_radius
    
    norm_sum_all = 0.0
    norm_sum_higher = 0.0
    
    # Le produit matriciel itératif O(N^4) est remplacé par une sommation vectorielle O(N)
    for n in range(1, N + 1):
        current_norm = float(np.sqrt(np.sum(evals_norm ** (2 * n))))
        norm_sum_all += current_norm
        
        if n >= 3:
            norm_sum_higher += current_norm
            
    if norm_sum_all <= 1e-12:
        return 0.0
        
    return norm_sum_higher / norm_sum_all

# Helper functions for the d'interpolation
def extract_parabolic_minimum(row, x_values):
    """
    Extracts the minimum of a row using parabolic interpolation.
    """
    idx_min = int(np.argmin(row))
    if 0 < idx_min < len(x_values) - 1:
        ya, yb, yc = row[idx_min-1], row[idx_min], row[idx_min+1]
        xc_p = x_values[idx_min+1] - x_values[idx_min]
        xa_p = x_values[idx_min-1] - x_values[idx_min]
        denom_par = (ya * xc_p - yc * xa_p)
        numer_par = (ya * xc_p**2 - yc * xa_p**2)
        if abs(denom_par) > 1e-12:
            delta = 0.5 * numer_par / denom_par
            return float(np.clip(x_values[idx_min] + delta, x_values[idx_min-1], x_values[idx_min+1]))
    return float(x_values[idx_min])

def extract_minima(heatmap_matrix, lambda_vals, window_len=5, poly_order=2):
    """
    Applies the Savitzky-Golay smoothing and extracts the sub-grid minima.
    """
    minima_axis = []
    is_2d_lambda = (len(lambda_vals.shape) == 2)
    
    for i in range(heatmap_matrix.shape[0]):
        row_smooth = savgol_filter(heatmap_matrix[i, :], window_length=window_len, polyorder=poly_order)
        x_values = lambda_vals[i, :] if is_2d_lambda else lambda_vals
        minima_axis.append(extract_parabolic_minimum(row_smooth, x_values))
    return np.array(minima_axis)


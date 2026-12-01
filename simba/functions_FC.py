import matplotlib.pyplot as plt
import numpy as np
import scipy as sp
import scipy.ndimage
import scipy.signal
import scipy.stats as stats
from tqdm import tqdm


def static_regime_time(ts, epsilon):
    """
    Estimate the onset index of the static regime, defined as the first time step
    where the mean absolute temporal increment across channels falls below epsilon.
    """
    indicator = np.mean(np.abs(np.diff(ts)), axis=0)
    zeros = np.where(indicator < epsilon)[0]
    return int(zeros[0]) if len(zeros) != 0 else int(ts.shape[1] - 1)


def low_rank_correlation(mat1, mat2, max_mode=10, spearman=True):
    """
    Compute the correlation between cumulative low-rank spectral approximations
    of two square matrices up to rank `max_mode`, sorted by descending eigenvalue magnitude.

    Returns:
        list[float]: Correlation values for cumulative ranks 1 to `max_mode`.
    """
    mat1 = np.asarray(mat1)
    mat2 = np.asarray(mat2)

    if (
        mat1.ndim != 2
        or mat1.shape[0] != mat1.shape[1]
        or mat2.ndim != 2
        or mat2.shape[0] != mat2.shape[1]
    ):
        raise ValueError("Input matrices must be square (2D).")
    if mat1.shape != mat2.shape:
        raise ValueError("Input matrices must have identical dimensions.")

    valp_mat1, vecp_mat1 = np.linalg.eig(mat1)
    valp_mat2, vecp_mat2 = np.linalg.eig(mat2)

    # Sort eigenmodes by descending eigenvalue magnitude
    idx1 = np.argsort(np.abs(valp_mat1))[::-1]
    idx2 = np.argsort(np.abs(valp_mat2))[::-1]
    valp_mat1, vecp_mat1 = valp_mat1[idx1], vecp_mat1[:, idx1]
    valp_mat2, vecp_mat2 = valp_mat2[idx2], vecp_mat2[:, idx2]

    dim = mat1.shape[0]
    max_mode = min(int(max_mode), dim)
    mat1_low_rank = np.zeros_like(mat1, dtype=complex)
    mat2_low_rank = np.zeros_like(mat2, dtype=complex)

    correlations = []
    for m in range(max_mode):
        v1 = vecp_mat1[:, m].reshape(dim, 1)
        v2 = vecp_mat2[:, m].reshape(dim, 1)
        mat1_low_rank += valp_mat1[m] * (v1 @ np.conj(v1.T))
        mat2_low_rank += valp_mat2[m] * (v2 @ np.conj(v2.T))

        corr = correlate_matrices(
            np.real(mat1_low_rank), np.real(mat2_low_rank), spearman=spearman
        )
        correlations.append(corr)

    return correlations


def compute_optimized_average(FC_matrices, FC_empirical, excluded, N_opt=250):
    """
    Compute the average functional connectivity matrix over the `N_opt` realizations
    that maximize correlation with the empirical matrix `FC_empirical`.
    """
    correlations = []
    for m in FC_matrices:
        try:
            r = correlate_matrices(FC_empirical, delete(m, excluded))
        except Exception:
            r = 0.0
        correlations.append(r)

    correlated_ids = np.argsort(correlations)[-N_opt:]
    FC_opt = np.mean(np.asarray(FC_matrices)[correlated_ids], axis=0)
    return FC_opt

def correlate_matrices(matrix1, matrix2, spearman=False):
    """
    Compute the Pearson or Spearman correlation between the upper-triangular
    off-diagonal entries of two square matrices.
    """
    triangle = np.triu_indices(matrix1.shape[0], 1)
    v1 = np.asarray(matrix1[triangle], dtype=float)
    v2 = np.asarray(matrix2[triangle], dtype=float)

    if np.std(v1) == 0.0 or np.std(v2) == 0.0:
        return 0.0

    if spearman:
        return float(stats.spearmanr(v1, v2)[0])
    return float(stats.pearsonr(v1, v2)[0])


def triu_vector(matrix, k=1):
    """
    Return the upper-triangular entries (offset k >= 1) of a square matrix as a 1D vector.
    """
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square (2D).")
    idx = np.triu_indices(matrix.shape[0], k)
    return matrix[idx]


def cosine_similarity_offdiag(matrix1, matrix2, k=1):
    """
    Cosine similarity between two matrices using their upper-triangular off-diagonal vectorization.
    """
    v1 = triu_vector(matrix1, k=k)
    v2 = triu_vector(matrix2, k=k)
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def matrix_distance(
    K: np.ndarray,
    M2: np.ndarray,
    eps: float = 1e-12,
    triu: bool = True,
    subtract_diag: bool = False,
) -> float:
    """
    Normalized Frobenius distance between two matrices: ||K - M2||_F / (||K||_F + eps).

    If triu=True, restricts the comparison to the upper triangle.
    If subtract_diag=True, subtracts the identity matrix from both inputs prior to evaluation.
    """
    K = np.asarray(K, dtype=float)
    M2 = np.asarray(M2, dtype=float)
    if subtract_diag:
        I = np.eye(K.shape[0])
        K = K - I
        M2 = M2 - I
    K_norm = float(np.linalg.norm(K, ord="fro"))
    denom = K_norm + float(eps)
    if triu:
        return float(np.linalg.norm(np.triu(K) - np.triu(M2), ord="fro") / denom)
    return float(np.linalg.norm(K - M2, ord="fro") / denom)


def cosine_similarity(
    M1: np.ndarray,
    M2: np.ndarray,
    triu: bool = False,
    k: int = 1,
    subtract_diag: bool = False,
) -> float:
    """
    Cosine similarity between two matrices.

    By default, evaluates cosine similarity on the full flattened matrices.
    If triu=True, restricts evaluation to the upper-triangular vector with diagonal offset k.
    If subtract_diag=True, subtracts the identity matrix from both inputs before evaluation.
    """
    M1 = np.asarray(M1, dtype=float)
    M2 = np.asarray(M2, dtype=float)
    if subtract_diag:
        I = np.eye(M1.shape[0])
        M1 = M1 - I
        M2 = M2 - I

    if triu:
        v1 = triu_vector(M1, k=k)
        v2 = triu_vector(M2, k=k)
    else:
        v1 = M1.ravel()
        v2 = M2.ravel()

    norm1 = float(np.linalg.norm(v1))
    norm2 = float(np.linalg.norm(v2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))


def pearson_correlation(
    M1: np.ndarray,
    M2: np.ndarray,
    triu: bool = False,
    k: int = 1,
    subtract_diag: bool = False,
) -> float:
    """
    Pearson correlation between two matrices' entries (flattened or upper-triangular).
    If subtract_diag=True, subtracts the identity matrix from both inputs before evaluation.
    """
    M1 = np.asarray(M1, dtype=float)
    M2 = np.asarray(M2, dtype=float)
    if subtract_diag:
        I = np.eye(M1.shape[0])
        M1 = M1 - I
        M2 = M2 - I
    if triu:
        v1 = triu_vector(M1, k=k)
        v2 = triu_vector(M2, k=k)
    else:
        v1 = M1.ravel()
        v2 = M2.ravel()

    if np.std(v1) == 0.0 or np.std(v2) == 0.0:
        return 0.0
    return float(stats.pearsonr(v1, v2)[0])


def spearman_correlation(
    M1: np.ndarray,
    M2: np.ndarray,
    triu: bool = False,
    k: int = 1,
    subtract_diag: bool = False,
) -> float:
    """
    Spearman rank correlation between two matrices' entries (flattened or upper-triangular).
    If subtract_diag=True, subtracts the identity matrix from both inputs before evaluation.
    """
    M1 = np.asarray(M1, dtype=float)
    M2 = np.asarray(M2, dtype=float)
    if subtract_diag:
        I = np.eye(M1.shape[0])
        M1 = M1 - I
        M2 = M2 - I
    if triu:
        v1 = triu_vector(M1, k=k)
        v2 = triu_vector(M2, k=k)
    else:
        v1 = M1.ravel()
        v2 = M2.ravel()

    if np.std(v1) == 0.0 or np.std(v2) == 0.0:
        return 0.0
    return float(stats.spearmanr(v1, v2).correlation)


def cosine_similarity_curve(
    reference: np.ndarray,
    matrices: np.ndarray,
    triu: bool = False,
    k: int = 1,
    subtract_diag: bool = False,
) -> np.ndarray:
    """
    Compute cosine similarity between a reference matrix (N, N) and a stack of matrices (T, N, N).
    """
    reference = np.asarray(reference)
    matrices = np.asarray(matrices)
    if matrices.ndim != 3:
        raise ValueError("matrices must have shape (T, N, N).")
    return np.array(
        [
            cosine_similarity(
                reference, matrices[i], triu=triu, k=k, subtract_diag=subtract_diag
            )
            for i in range(matrices.shape[0])
        ],
        dtype=float,
    )


def delete(array, deleted):
    """
    Delete specified row and column indices from a square matrix.
    """
    truncated = np.copy(array)
    truncated = np.delete(truncated, deleted, axis=0)
    truncated = np.delete(truncated, deleted, axis=1)
    return truncated


def KDE_data_estimated(empirical_distribution, n_values):
    """
    Sample `n_values` non-negative entries from a Gaussian kernel density estimate
    fitted to `empirical_distribution`.
    """
    SC_kde = stats.gaussian_kde(empirical_distribution)
    samples = []
    while len(samples) < n_values:
        draw = SC_kde.resample(1)
        if draw >= 0:
            samples.append(draw.item())
    return np.array(samples)


def generate_tiled_connectivity(
    SC_in, aSym_factor, KDE=False, sloop=0.0, K_noise_std=0.0, IE_ratio=5 / 9
):
    """
    Construct a 2N x 2N excitatory-inhibitory (Wilson-Cowan type) connectivity matrix
    by tiling an N x N empirical structural connectivity matrix `SC_in`.
    """
    N = SC_in.shape[0]
    empirical_data = [
        SC_in[i, j]
        for i in range(SC_in.shape[0])
        for j in range(SC_in.shape[1])
        if i != j
    ]
    SC4 = np.tile(SC_in, (2, 2)).astype(float)
    SC4[:, N:] *= -1.0

    if KDE:
        diag1 = KDE_data_estimated(empirical_data, N)
        diag2 = KDE_data_estimated(empirical_data, N)
    else:
        diag1 = np.random.choice(empirical_data, N)
        diag2 = np.random.choice(empirical_data, N)

    for k in range(N):
        SC4[N + k, k] = diag1[k]   # Excitatory to inhibitory (E -> I)
        SC4[k, N + k] = -diag2[k]  # Inhibitory to excitatory (I -> E)

    if sloop != 0.0:
        for i in range(N):
            SC4[i, i] = sloop
            SC4[N + i, N + i] = -sloop

    if K_noise_std > 0.0:
        SC4 += np.random.normal(0.0, K_noise_std, SC4.shape)

    SC4[:N, :N] *= aSym_factor
    SC4[N:, N:] *= aSym_factor
    SC4[:, N:] *= IE_ratio

    return SC4


def FC4_to_FC(FC4):
    """
    Reduce a 2N x 2N excitatory-inhibitory functional connectivity matrix to N x N
    by averaging homologous excitatory and inhibitory blocks.
    """
    N_SC = int(FC4.shape[0] // 2)
    FC = 0.5 * (FC4[:N_SC, :N_SC] + FC4[N_SC:, N_SC:])
    return FC


def region_average_currents(ts):
    """
    Average time series across homologous excitatory and inhibitory populations.
    """
    N_SC = int(ts.shape[0] // 2)
    return 0.5 * (ts[:N_SC, :] + ts[N_SC:, :])


def compute_correlation_matrix(timeseries):
    """
    Compute the Pearson correlation matrix from a (N, T) time-series array,
    setting the main diagonal to zero.
    """
    corr = np.corrcoef(timeseries)
    np.fill_diagonal(corr, 0.0)
    return corr


def compute_phase_coherence(signal1, signal2):
    """
    Compute the time-averaged phase coherence between two 1D phase signals (in radians).
    """
    complex_phase_difference = np.exp(1j * (signal1 - signal2))
    return float(np.abs(np.mean(complex_phase_difference)))


def compute_order_schroder2017(ts, A, series_out=True, last_only=False):
    """
    Compute the network-weighted synchronization order parameter of Schroeder et al. (2017):
    r_net(t) = (sum_{i,j} A_{ij} cos(theta_i(t) - theta_j(t))) / sum_{i,j} A_{ij}.
    Uses a memory-efficient O(N * T) matrix-product formulation.
    """
    if A.shape[0] != ts.shape[0]:
        raise ValueError(
            "Adjacency matrix A must match the number of oscillators in ts."
        )

    N, T = ts.shape
    deg_sum = float(np.sum(A))
    if abs(deg_sum) < 1e-12:
        return 0.0 if (last_only or not series_out) else np.zeros(T, dtype=float)

    if last_only:
        phi_last = ts[:, -1]
        cos_l = np.cos(phi_last)
        sin_l = np.sin(phi_last)
        order = float(np.sum(cos_l * (A @ cos_l) + sin_l * (A @ sin_l)) / deg_sum)
        return order

    cos_t = np.cos(ts)
    sin_t = np.sin(ts)
    order_series = np.sum(cos_t * (A @ cos_t) + sin_t * (A @ sin_t), axis=0) / deg_sum

    if series_out:
        return order_series
    return float(np.mean(order_series))


def compute_order(ts, series_out=True, last_only=False):
    """
    Compute the standard Kuramoto order parameter R(t) = |(1/N) sum_j exp(i * theta_j(t))|.
    """
    if last_only:
        return float(np.abs(np.mean(np.exp(1j * ts[:, -1]), axis=0)))
    if series_out:
        return np.abs(np.mean(np.exp(1j * ts), axis=0))
    return float(np.mean(np.abs(np.mean(np.exp(1j * ts), axis=0))))


def compute_cosine_difference_matrix(ts):
    """
    Vectorized computation of the time-averaged pairwise cosine phase-difference matrix:
    C_{jk} = (1 / T) * sum_t cos(theta_j(t) - theta_k(t)).
    """
    ph = np.exp(1j * ts)
    T = ts.shape[1]
    M = (ph @ ph.conj().T) / float(T)
    return M.real


def compute_phase_coherence_matrix(ts):
    """
    Vectorized computation of the pairwise phase coherence matrix:
    R_{jk} = |(1 / T) * sum_t exp(i * (theta_j(t) - theta_k(t)))|.
    """
    ph = np.exp(1j * ts)
    T = ts.shape[1]
    M = (ph @ ph.conj().T) / float(T)
    return np.abs(M)


def autocorr_normalized(x, max_lag=None):
    """
    Compute the normalized autocorrelation function of a 1D time series up to `max_lag`.
    """
    x = np.asarray(x, dtype=float) - np.mean(x)
    T = x.shape[0]
    if max_lag is None:
        max_lag = T // 2
    result = np.correlate(x, x, mode="full")
    result = result[T - 1 : T + max_lag]
    if result[0] != 0.0:
        result = result / result[0]
    return result


def normalize(array):
    """
    Min-max normalize array entries to the [0, 1] interval.
    """
    normalized = np.array(array, dtype=float, copy=True)
    span = float(np.max(normalized) - np.min(normalized))
    if span == 0.0:
        return np.zeros_like(normalized)
    return (normalized - float(np.min(normalized))) / span


def standardize(array):
    """
    Standardize array entries to zero mean and unit standard deviation (z-score).
    """
    standardized = np.array(array, dtype=float, copy=True)
    std = float(np.std(standardized))
    if std == 0.0:
        return np.zeros_like(standardized)
    return (standardized - float(np.mean(standardized))) / std


def get_control_points(p0, p1, p2, t=0.5):
    """
    Compute cubic Bezier control points around vertex `p1` given adjacent vertices `p0` and `p2`.
    """
    d01 = np.linalg.norm(p1 - p0)
    d12 = np.linalg.norm(p2 - p1)
    denom = d01 + d12
    if denom == 0.0:
        return p1.copy(), p1.copy()
    fa = t * d01 / denom
    fb = t * d12 / denom
    p1a = p1 - fa * (p2 - p0)
    p1b = p1 + fb * (p2 - p0)
    return p1a, p1b


def bezier_curve(p0, p1, p2, p3, n_points=100):
    """
    Evaluate a cubic Bezier curve defined by control points `p0`, `p1`, `p2`, `p3`.
    """
    t = np.linspace(0.0, 1.0, n_points)[:, None]
    curve = (
        (1.0 - t) ** 3 * p0
        + 3.0 * (1.0 - t) ** 2 * t * p1
        + 3.0 * (1.0 - t) * t**2 * p2
        + t**3 * p3
    )
    return curve


def polynomial_fit(x, args):
    """
    Evaluate a polynomial at `x` given coefficients `args` in descending power order.
    """
    return np.polyval(args, x)


def polyfit_maximum(x, y, deg, res_factor, show=False):
    """
    Fit a polynomial of degree `deg` to `(x, y)` and return the coordinates `(x_max, y_max)`
    of its maximum on a refined grid of density `len(x) * res_factor`.
    """
    x_fit = np.linspace(np.min(x), np.max(x), int(len(x) * res_factor))
    polyfit_args = np.polyfit(x, y, deg)
    polyn = polynomial_fit(x_fit, polyfit_args)
    if show:
        plt.scatter(x, y, color="black")
        plt.plot(x_fit, polyn, linestyle="--", color="gray")
        plt.show()

    max_id = int(np.argmax(polyn))
    return (float(x_fit[max_id]), float(np.max(polyn)))


def gaussienne(x, A, B, C):
    """
    Evaluate the Gaussian function A * exp(-B * (x - C)^2).
    """
    return A * np.exp(-1.0 * B * (x - C) ** 2)


def sigmoid(x, x0, k, A):
    """
    Evaluate the logistic sigmoid function A / (1 + exp(-k * (x - x0))).
    """
    return A / (1.0 + np.exp(-k * (x - x0)))


def convolve_with_exp(ts, tau):
    """
    Convolve a 1D time series `ts` with an exponential decay kernel of time constant `tau`.
    """
    t = np.linspace(0.0, ts[-1], ts.shape[0])
    return sp.signal.convolve(ts, exponential(t, tau))[: len(t)]


def exponential(t, tau):
    """
    Evaluate the exponential decay kernel exp(-t / tau).
    """
    return np.exp(-1.0 * (t / tau))


def fact(x):
    """
    Compute the factorial of a positive integer `x`.
    """
    val = 1
    for i in range(int(x) - 1):
        val *= x - i
    return val


def baseline_minfilter(signal, window=300, sigma1=5, sigma2=100, debug=False):
    """
    Estimate a smooth baseline of a 1D signal using Gaussian pre-smoothing,
    a sliding minimum filter, and Gaussian post-smoothing.
    """
    signal_flatstart = np.copy(signal)
    signal_flatstart[0] = signal[1]
    smooth = sp.ndimage.gaussian_filter1d(signal_flatstart, sigma1)
    mins = sp.ndimage.minimum_filter1d(smooth, window)
    baseline = sp.ndimage.gaussian_filter1d(mins, sigma2)
    if debug:
        return np.asarray([smooth, mins, baseline])
    return baseline


def compute_dff_using_minfilter(timeseries, window=200, sigma1=0.1, sigma2=50):
    """
    Compute relative fluorescence changes (dF/F) across a 2D array of time series
    using `baseline_minfilter`.
    """
    dff = np.zeros(timeseries.shape)
    for i in range(timeseries.shape[0]):
        if np.any(timeseries[i]):
            baseline = baseline_minfilter(
                timeseries[i], window=window, sigma1=sigma1, sigma2=sigma2
            )
            dff[i] = (timeseries[i] - baseline) / (baseline + 1.0)
    return dff

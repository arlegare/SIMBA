import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import scipy as sp
import numpy as np
import scipy.stats as stats

def static_regime_time(ts, epsilon): 
    """
    On considère que le régime est statique lorsque la moyenne des variations absolues des séries temporelles est inférieure à un seuil epsilon.
    """

    indicateur = np.mean(np.abs(np.diff(ts)), axis=0)
    zeros = np.where(indicateur < epsilon)[0]

    return (zeros[0] if len(zeros) != 0 else ts.shape[1]-1)


def low_rank_correlation(mat1, mat2, max_mode=10, spearman=True):
    """
    Cette fonction prend deux matrices symétriques de même dimension et calcule la corrélation
    entre leurs approximations de bas rang, construites à partir des "max_mode" modes propres.
    La corrélation est calculée soit avec la méthode de Pearson, soit avec celle de Spearman.
    
    Renvoie :
        correlations [float] : liste de valeurs de corrélations pour chaque mode jusqu'à "max_mode"
    """

    A = mat1.shape[0] == mat1.shape[1]
    B = mat2.shape[0] == mat2.shape[1]
    C = mat1.shape[0] == mat2.shape[0]
    if A or B:
        ValueError("Matrice(s) non symétrique(s)")
    elif C:
        ValueError("Dimensions des matrices non compatibles")

    valp_mat1, vecp_mat1 = np.linalg.eig(mat1)
    valp_mat2, vecp_mat2 = np.linalg.eig(mat2)
    dim = mat1.shape[0]

    max_mode = min(max_mode, dim)
    mat1_low_rank = np.zeros_like(mat1, dtype="complex")
    mat2_low_rank = np.zeros_like(mat2, dtype="complex")

    correlations = []
    for m in range(max_mode):
        v1 = vecp_mat1[:, m].reshape(dim, 1)
        v2 = vecp_mat2[:, m].reshape(dim, 1)
        mat1_low_rank += valp_mat1[m]*(v1 @ np.conj(v1.T))
        mat2_low_rank += valp_mat2[m]*(v2 @ np.conj(v2.T))
        
        corr = correlate_matrices(np.real(mat1_low_rank), np.real(mat2_low_rank), spearman)

        correlations.append(corr)

    return correlations


def compute_optimized_average(FC_matrices, FC_empirical, excluded, N_opt=250):
    """
    Outil pour calculer la moyenne optimisée des matrices de connectivité fonctionnelle parmi un bassin de N_opt matrices.
    """

    correlations = []
    for m in FC_matrices:
        try:
            r = correlate_matrices(FC_empirical, delete(m, excluded))
        except:
            r = 0
        correlations.append(r)
    
    correlated_ids = np.argsort(correlations)[-N_opt:]
    FC_opt = np.mean(np.array(FC_matrices)[correlated_ids], axis=0)
    
    return FC_opt

def correlate_matrices(matrix1, matrix2, spearman=False):
    """
        Fonction pour calculer la corrélation entre deux matrices symétriques.
        On déroule les triangles puis on calcule la corrélation entre les deux vecteurs ainsi formés
        avec soit la méthode de Pearson (linéaire), soit la méthode de Spearman (non linéaire). 
    """

    triangle = np.triu_indices(matrix1.shape[0], 1)

    if spearman:
        return sp.stats.spearmanr(matrix1[triangle], matrix2[triangle])[0]
    else:
        return sp.stats.pearsonr(matrix1[triangle], matrix2[triangle])[0]


def triu_vector(matrix, k=1):
    """Return the upper-triangular (k>=1) entries of a square matrix as a 1D vector."""

    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square (2D)")
    idx = np.triu_indices(matrix.shape[0], k)
    return matrix[idx]


def cosine_similarity_offdiag(matrix1, matrix2, k=1):
    """Cosine similarity between two matrices using their upper-triangle off-diagonal vectorization."""

    v1 = triu_vector(matrix1, k=k)
    v2 = triu_vector(matrix2, k=k)
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def matrix_distance(K: np.ndarray, M2: np.ndarray, eps: float = 1e-12, triu: bool = True,
                    subtract_diag: bool = False) -> float:
    """Normalized Frobenius distance between two matrices.

    Returns $\|K - M2\|_F / (\|K\|_F + eps)$.
    If triu=True, uses np.triu() on both matrices before computing the norm.
    If subtract_diag=True, subtracts the identity from both K and M2 before
    computing the norm (i.e. compares off-diagonal structure).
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


def cosine_similarity(M1: np.ndarray, M2: np.ndarray, triu: bool = False, k: int = 1,
                      subtract_diag: bool = False) -> float:
    """Cosine similarity between two matrices.

    By default computes cosine similarity on the full flattened matrices.
    If triu=True, computes it on the upper triangle vector (k controls the diagonal offset).
    If subtract_diag=True, subtracts the identity from both matrices before computing
    the similarity (compares off-diagonal structure; numerically equivalent to a
    standard cosine when M1 has zero diagonal, but normalises M2 by ‖M2−I‖ instead
    of ‖M2‖, giving a more interpretable value for FC matrices whose diagonal equals 1).
    Returns a value in [-1, 1].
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


def pearson_correlation(M1: np.ndarray, M2: np.ndarray, triu: bool = False, k: int = 1,
                        subtract_diag: bool = False) -> float:
    """Pearson correlation between two matrices' entries (flattened or upper triangle).

    If subtract_diag=True, subtracts the identity from both matrices before computing
    the correlation (compares off-diagonal structure).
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
    return float(sp.stats.pearsonr(v1, v2)[0])


def spearman_correlation(M1: np.ndarray, M2: np.ndarray, triu: bool = False, k: int = 1,
                         subtract_diag: bool = False) -> float:
    """Spearman correlation between two matrices' entries (flattened or upper triangle).

    If subtract_diag=True, subtracts the identity from both matrices before computing
    the correlation (compares off-diagonal structure).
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
    return float(sp.stats.spearmanr(v1, v2).correlation)


def cosine_similarity_curve(reference: np.ndarray, matrices: np.ndarray, triu: bool = False,
                            k: int = 1, subtract_diag: bool = False) -> np.ndarray:
    """Vectorized helper to compute cosine similarity against a stack of matrices.

    reference: (N, N)
    matrices: (T, N, N)
    subtract_diag: if True, subtracts the identity from both reference and each matrix
                   before computing cosine similarity (see cosine_similarity).
    returns: (T,)
    """

    reference = np.asarray(reference)
    matrices = np.asarray(matrices)
    if matrices.ndim != 3:
        raise ValueError("matrices must have shape (T, N, N)")
    return np.array([cosine_similarity(reference, matrices[i], triu=triu, k=k,
                                       subtract_diag=subtract_diag)
                     for i in range(matrices.shape[0])], dtype=float)



def delete(array, deleted):
    """
    Fonction pour supprimer les lignes et les colonnes d'une matrice.
    """

    truncated = np.copy(array)
    truncated = np.delete(truncated, deleted, axis=0)
    truncated = np.delete(truncated, deleted, axis=1)

    return truncated


def KDE_data_estimated(empirical_distribution, n_values):
    """
    Estimation des valeurs des diagonales de la matrice de connectivité à partir de la distribution empirique des valeurs non nulles.
    """
    SC_kde = stats.gaussian_kde(empirical_distribution)
    echant = []
    while len(echant) < n_values:
        pige = SC_kde.resample(1)
        if pige >= 0:
            echant.append(pige.item())

    return np.array(echant)


def generate_tiled_connectivity(SC_in, aSym_factor, KDE=False, sloop=0.0, K_noise_std=0.0, IE_ratio=5/9):
    """
    Méthode pour générer une matrice de connectivité K (ou W) du modèle Wilson-Cowan à partir d'une matrice de connectivité empirique SC_in.
    On double la dimensionnalité de la matrice d'entrée SC_in, en ajoutant des valeurs sur les diagonales et en appliquant un bruit gaussien.
    Les valeurs sur les diagonales sont tirées de la distribution empirique des valeurs non nulles de SC_in, ou estimées par KDE si KDE=True.
    On applique un facteur aSym_factor sur les blocs non diagonaux, lesquels contribuent à l'activité oscillatoire.
    """

    N = SC_in.shape[0]
    empirical_data = [SC_in[i, j] for i in range(SC_in.shape[0]) for j in range(SC_in.shape[1]) if i != j] # On exclut les zéros issus de la diagonale principale.
    SC4 = np.tile(SC_in, (2, 2)) # Construction de SC4 (matrice étendue 2N x 2N)
    SC4[:, N:] *= -1  # EI et IE de signes opposés.
    if KDE: # On utilise la méthode de KDE pour estimer les valeurs des diagonales.
        diag1 = KDE_data_estimated(empirical_data, N)
        diag2 = KDE_data_estimated(empirical_data, N)
    else: # On tire les valeurs parmi les entrées non nulles la matrice SC.
        diag1 = np.random.choice(empirical_data, N)
        diag2 = np.random.choice(empirical_data, N)
    for k in range(N):
        SC4[N + k, k] = diag1[k]   # Connexions I -> E
        SC4[k, N + k] = -diag2[k]  # Connexions E -> I
    if sloop != 0: # Si on a un auto-couplage, on l'ajoute sur les diagonales.
        for i in range(N):
            SC4[i, i] = sloop
            SC4[N + i, N + i] = -sloop

    SC4 += np.random.normal(0, K_noise_std, SC4.shape) 
    SC4[:N, :N] *= aSym_factor
    SC4[N:, N:] *= aSym_factor
    SC4[:, N:] *= IE_ratio

    return SC4

def FC4_to_FC(FC4):
    """
    Conversion d'une matrice de connectivité fonctionnelle FC4 (2N x 2N) en une matrice FC (N x N) par moyennage des régions E-I homologues.
    """

    N_SC = int(FC4.shape[0]/2)
    FC = 0.5*(FC4[:N_SC,:N_SC] + FC4[N_SC:,N_SC:])

    return FC

def region_average_currents(ts):
    """
    Moyennage des courants pour les régions E-I homologues.
    """

    N_SC = int(ts.shape[0]/2)

    return 0.5*(ts[:N_SC,:] + ts[N_SC:,:])


def compute_correlation_matrix(timeseries):
    """
    Calcul matriciel de la matrice de corrélation (vectorisé avec NumPy).
    timeseries : array (N, T)
    Retourne une matrice (N, N) ; la diagonale est mise à 0 pour être cohérent avec la structure.
    """
    corr = np.corrcoef(timeseries)  # shape (N, N)
    np.fill_diagonal(corr, 0.0)     # garder la diagonale à 0 comme dans l'implémentation initiale

    return corr

def compute_phase_coherence(signal1, signal2):
    complex_phase_difference = np.exp(1j * (signal1 - signal2))
    R = np.abs(np.mean(complex_phase_difference))

    return R

def compute_order_schroder2017(ts, A, series_out=True, last_only=False):
    """
    Ordre de synchronisation de Schröder et al. 2017.
    """
    if A.shape[0] != ts.shape[0]:
        raise ValueError("La matrice A doit avoir le même nombre de lignes que le nombre de séries temporelles dans ts.")

    N, T = ts.shape
    degrees = np.sum(A, axis=1)
    deg_sum = np.sum(degrees)

    if last_only:
        # Paramètre d'ordre pour le dernier pas de temps
        order = np.sum(A * np.cos(ts[:, -1][:, None] - ts[:, -1][None, :])) / deg_sum
        return order
    elif series_out:
        # Paramètre d'ordre pour chaque pas de temps
        order_series = np.sum(A[:, :, None] * np.cos(ts[:, None, :] - ts[None, :, :]), axis=(0, 1)) / deg_sum
        return order_series
    else:
        # Moyenne du paramètre d'ordre sur tous les pas de temps
        order = np.sum(A[:, :, None] * np.cos(ts[:, None, :] - ts[None, :, :])) / (deg_sum * T)
        return order

def compute_order(ts, series_out=True, last_only=False): # On prend en argument une liste de séries temporelles
    if series_out:
        return np.abs(np.mean(np.exp(1j*ts), axis=0))
    elif last_only:
        return np.abs(np.mean(np.exp(1j*ts[:,-1]), axis=0))
    else: # Moyenne sur la durée.
        return np.abs(np.mean(np.mean(np.exp(1j*ts), axis=0)))

def compute_cosine_difference_matrix(ts):
    """
    Vectorized computation of pairwise cosine difference.
    ts: array shape (N, T) of phases
    returns: (N, N) real matrix with entries |mean(cos(phi_i - phi_j))|
    """
    ph = np.exp(1j * ts)             
    T = ts.shape[1]
    M = (ph @ ph.conj().T) / T        
    return M.real

def compute_phase_coherence_matrix(ts):
    """
    Vectorized computation of pairwise phase coherence.
    ts: array shape (N, T) of phases
    returns: (N, N) real matrix with entries |mean(exp(1j*(phi_i - phi_j)))|
    """
    ph = np.exp(1j * ts)             
    T = ts.shape[1]
    M = (ph @ ph.conj().T) / T        
    return np.abs(M)

def compute_phase_coherence(signal1, signal2):
    complex_phase_difference = np.exp(1j * (signal1 - signal2))
    R = np.abs(np.mean(complex_phase_difference))

    return R

def autocorr_normalized(x, max_lag=None):
    """
    Renvoie la fonction d'autocorrélation d'une série temporelle.
    """

    x = x - np.mean(x) # On centre les séries temporelles en fonction de leur moyenne régionale.
    T = x.shape[0]
    if max_lag is None: # On ne peut pas imposer un délai supérieur à la moitié de la durée totale.
        max_lag = T // 2
    result = np.correlate(x, x, mode='full')
    result = result[T - 1 : T + max_lag]
    result /= result[0] # On normalise.

    return result

def normalize(array):  # normalisation des entrées de l'array
    """ Normalise les entrées de l'array entre 0 et 1. """
    normalized = np.copy(array)
    factor = (np.max(array)-np.min(array))**(-1)
    normalized *= factor
    transl = np.min(normalized)
    
    return normalized - transl

def standardize(array):  # standardisation des entrées de l'array
    """ Standardise les entrées de l'array pour avoir une moyenne de 0 et un écart-type de 1. """
    standardized = np.copy(array)
    factor = (np.std(array))**(-1)
    transl = np.min(array)

    return factor*(standardized - transl)

def get_control_points(p0, p1, p2, t=0.5):
    d01 = np.linalg.norm(p1 - p0)
    d12 = np.linalg.norm(p2 - p1)
    fa = t * d01 / (d01 + d12) 
    fb = t * d12 / (d01 + d12) 
    p1a = p1 - fa * (p2 - p0)  
    p1b = p1 + fb * (p2 - p0)  

    return p1a, p1b

def bezier_curve(p0, p1, p2, p3, n_points=100):
    t = np.linspace(0, 1, n_points)[:, None]
    curve = (1 - t)**3 * p0 + 3 * (1 - t)**2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3

    return curve

def polynomial_fit(x,args):
    # Fonction pour calculer l'ordonnée du polynôme de meilleur ajustement
    ordonnee = 0
    for i,arg in enumerate(args):
        pow = len(args)-i-1
        ordonnee += arg*x**pow

    return ordonnee

def polyfit_maximum(x,y,deg, res_factor, show=False): # x, y, degré, facteur d'augmentation de densité de points
    x_fit = np.linspace( np.min(x), np.max(x), int(len(x)*res_factor) )
    polyfit_args = np.polyfit(x, y,  deg) # coefficients du polynôme de meilleur ajustement linéaire de degré N
    polyn = [ polynomial_fit(x_, polyfit_args) for x_ in x_fit]
    if show:
        plt.scatter(x,y, color="black")
        plt.plot(x_fit, polyn, linestyle="--", color="gray")
        plt.plot()
        plt.show()

    max_id = np.argmax(polyn)

    return (x_fit[max_id], np.max(polyn)) # On renvoie le minimum absolu en coordonnées (x,y)

def gaussienne(x, A, B, C): 

    return A*np.exp(-1*B*(x-C)**2) 

def sigmoid(x, x0, k, A):
     y = A / (1 + np.exp(-k*(x-x0)))

     return y

def convolve_with_exp(ts, tau):
    t = np.linspace(0, ts[-1], ts.shape[0])

    return sp.signal.convolve(ts, exponential(t, tau))[:len(t)]

def exponential(t, tau):

    return np.exp(-1 * (t / tau))

def fact(x):
    val = 1 
    for i in range(int(x)-1):
        val *= (x-i)

    return val

def baseline_minfilter(signal, window=300, sigma1=5, sigma2=100, debug=False):
    signal_flatstart = np.copy(signal)
    signal_flatstart[0] = signal[1]
    smooth = sp.ndimage.gaussian_filter1d(signal_flatstart, sigma1)
    mins = sp.ndimage.minimum_filter1d(smooth, window)
    baseline = sp.ndimage.gaussian_filter1d(mins, sigma2)
    if debug:
        debug_out = np.asarray([smooth, mins, baseline])
        return debug_out
    else:
        return baseline


def compute_dff_using_minfilter(timeseries, window=200, sigma1=0.1, sigma2=50):
    dff = np.zeros(timeseries.shape)
    for i in range(timeseries.shape[0]):
        if np.any(timeseries[i]):
            baseline = baseline_minfilter(timeseries[i], window=window, sigma1=sigma1, sigma2=sigma2)
            dff[i] = (timeseries[i] - baseline) / (baseline+1)

    return dff

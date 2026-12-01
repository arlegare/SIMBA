# -*- coding: utf-8 -*-
import networkx as nx
import numpy as np
import pandas as pd
import scipy.io
import warnings
from pathlib import Path
import zipfile
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from utils.analytical_tools import error_lower_bound, theoretical_max_cosine_similarity

# Suppression des avertissements liés aux formats empiriques
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings('ignore', module='scipy.io')
pd.options.mode.chained_assignment = None

def binarize_undirected_by_density(weighted_adj: np.ndarray, target_density: float = 0.25, use_absolute: bool = False) -> np.ndarray:
    W = np.asarray(weighted_adj, dtype=float)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(f"Expected square matrix, got shape={W.shape}")
    if not (0.0 <= target_density <= 1.0):
        raise ValueError("target_density must be in [0,1]")

    n = W.shape[0]
    np.fill_diagonal(W, 0.0)
    
    W = 0.5 * (W + W.T)
    if use_absolute:
        W = np.abs(W)

    iu = np.triu_indices(n, k=1)
    w = np.nan_to_num(W[iu], nan=-np.inf)
    m_possible = w.size
    # m_keep = int(np.round(target_density * m_possible))
    # m_keep = int(np.clip(m_keep, 0, m_possible))

    # Compter les arêtes réelles
    m_nonzero = np.count_nonzero(w > 1e-12)     
    m_keep = int(np.round(target_density * m_possible))
    
    # Pour éviter de compter artificiellement de nouvelles arêtes
    m_keep = min(m_keep, m_nonzero) 
    m_keep = int(np.clip(m_keep, 0, m_possible))

    A = np.zeros((n, n), dtype=float)
    if m_keep == 0:
        return A
    if m_keep == m_possible:
        A[iu] = 1
        A = A + A.T
        np.fill_diagonal(A, 0.0)
        return A

    idx = np.argpartition(-w, m_keep - 1)[:m_keep]
    A[iu[0][idx], iu[1][idx]] = 1.0
    A = A + A.T
    np.fill_diagonal(A, 0.0)
    return A

def get_graph_stats(W):
    """Fonction utilitaire pour calculer les propriétés d'une matrice donnée."""
    A = (np.abs(W) > 1e-12).astype(float)
    np.fill_diagonal(A, 0.0)
    A = 0.5 * (A + A.T)
    A = (A > 0).astype(float)
    
    G = nx.from_numpy_array(A)
    N = len(G)
    
    if N > 0:
        gcc_nodes = max(nx.connected_components(G), key=len)
        gcc_pct = (len(gcc_nodes) / N) * 100.0
        deg = float(np.mean([d for n, d in G.degree()]))
        C = nx.average_clustering(G)
        dmin = error_lower_bound(A)
        rmax = theoretical_max_cosine_similarity(A)
        
        try:
            A_sparse = csr_matrix(A)
            # Extraction des valeurs propres algébriques maximale et minimale
            val_max = eigsh(A_sparse, k=1, which='LA', return_eigenvectors=False)[0]
            val_min = eigsh(A_sparse, k=1, which='SA', return_eigenvectors=False)[0]
            
            # Normalisation : tend vers 0 pour un graphe biparti pur
            spectral_asymmetry = (val_max + val_min) / abs(val_max) if val_max != 0 else np.nan
        except Exception:
            spectral_asymmetry = np.nan
            
    else:
        gcc_pct, deg, C, dmin, rmax, spectral_asymmetry = 0.0, 0.0, 0.0, 1.0, 0.0, np.nan
        
    return N, gcc_pct, deg, C, dmin, rmax, spectral_asymmetry


def extract_network_properties(W_raw, W_bin, bin_method, name=""):
    """
    Extrait et compare les invariants topologiques avant et après le traitement de binarisation.
    La variable mu_2 a été retirée pour alléger les calculs.
    """
    N_raw, gcc_raw, deg_raw, C_raw, dmin_raw, rmax_raw, spectral_asymmetry_raw = get_graph_stats(W_raw)
    N_bin, gcc_bin, deg_bin, C_bin, dmin_bin, rmax_bin, spectral_asymmetry_bin = get_graph_stats(W_bin)
    
    print(f"─── {name} ─────────────────────────────")
    print(f"  Filtre appliqué : {bin_method}")
    print(f"  Noeuds (N)      : {N_raw}")
    print(f"                   [ Pré-traitement ]    [ Post-traitement ]")
    print(f"  Fraction GCC   : {gcc_raw:^18.2f} {gcc_bin:^18.2f}")
    print(f"  Degré moyen    : {deg_raw:^18.3f} {deg_bin:^18.3f}")
    print(f"  Clustering (C) : {C_raw:^18.4f} {C_bin:^18.4f}")
    print(f"  Borne d_min    : {dmin_raw:^18.4f} {dmin_bin:^18.4f}")
    print(f"  Borne r_max    : {rmax_raw:^18.4f} {rmax_bin:^18.4f}")
    print(f"  Asymétrie spectrale : {spectral_asymmetry_raw:^18.4f} {spectral_asymmetry_bin:^18.4f}\n")
    
    # S'assure que la matrice finale retournée pour la simulation est strictement propre et symétrique
    A_sym = (np.abs(W_bin) > 1e-12).astype(float)
    np.fill_diagonal(A_sym, 0.0)
    A_sym = 0.5 * (A_sym + A_sym.T)
    return (A_sym > 0).astype(float), C_bin, spectral_asymmetry_bin


def binarize_matrix(W, method="threshold", alpha=0.05, target_density=0.25):
    """
    Binarisation unifiée incluant le filtre de disparité pour les réseaux denses.
    """
    W = np.asarray(W, dtype=float)
    np.fill_diagonal(W, 0.0)
    W = 0.5 * (W + W.T) # Symétrisation initiale
    
    if method == "density":
        return binarize_undirected_by_density(W, target_density=target_density)
        
    elif method == "disparity":
        # Implémentation du Disparity Filter (Serrano et al., PNAS 2009)
        N = W.shape[0]
        A_bin = np.zeros((N, N), dtype=float)
        
        # Degré (k) et force (s) de chaque noeud
        mask_nonzero = W > 1e-12
        K = np.sum(mask_nonzero, axis=1)
        S = np.sum(W, axis=1)
        
        # Calcul des poids normalisés P_ij = W_ij / S_i
        with np.errstate(divide='ignore', invalid='ignore'):
            P = np.where(S[:, None] > 0, W / S[:, None], 0.0)
            
        # Calcul de la p-value sous le modèle nul géométrique
        alpha_mat = np.ones_like(W) # Initialisation à 1 (non significatif par défaut)
        for i in range(N):
            if K[i] > 1:
                alpha_mat[i, :] = (1.0 - P[i, :])**(K[i] - 1)
            elif K[i] == 1:
                # Si le noeud n'a qu'une arête, elle porte 100% du flux (toujours significative)
                alpha_mat[i, mask_nonzero[i, :]] = 0.0
                
        # Une arête est préservée si la p-value est sous le seuil alpha pour au moins un des deux noeuds
        mask_keep = mask_nonzero & ((alpha_mat < alpha) | (alpha_mat.T < alpha))
        A_bin[mask_keep] = 1.0
        
        return A_bin
        
    else: 
        # "threshold" : binarisation absolue par défaut pour les réseaux physiquement discrets
        return (np.abs(W) > 1e-12).astype(float)

def get_network_weight_matrix(category, graph_name, path_str="data/graphs/"):
    base_path = Path(path_str) / category
    A = None
    bin_method = "threshold"
    density = 0.25 # Densité cible par défaut pour les méthodes basées sur la densité (disparity filter ou binarisation par densité)

    if category == "connectomes":
        if graph_name == "celegans":
            A = np.array(np.load(base_path / "C_Elegans.npy"))
            bin_method = "threshold"
        elif graph_name == "mouse_meso":
            A = pd.read_csv(base_path / "mouse_connectome-Oh_Nature_2014.csv", header=None).values
            bin_method = "threshold"
        elif graph_name == "zebrafish_meso":
            A = np.array(np.load(base_path / "SC_matrix_undirected_terminals_expanded.npy"))
            bin_method = "density" # Retour à la densité (25%) pour préserver C
        elif "pdumerilii" in graph_name:
            G = nx.read_graphml(base_path / f"{graph_name}.xml")
            A = nx.to_numpy_array(G, weight='weight')
            bin_method = "density" # Retour à la densité
            
    elif category == "ecological":
        if graph_name == "little_rock":
            df = pd.read_csv(base_path / "foodweb_little_rock" / "out.maayan-foodweb", sep=r'\s+', header=None, comment='%')
            G = nx.from_pandas_edgelist(df, source=0, target=1, create_using=nx.DiGraph)
            A = nx.to_numpy_array(G).T
            bin_method = "threshold"
        elif graph_name == "baywet":
            df = pd.read_csv(base_path / "foodweb_baywet" / "out.foodweb-baywet", sep=r'\s+', header=None, comment='%')
            weight_col = 2 if df.shape[1] > 2 else None
            G = nx.from_pandas_edgelist(df, source=0, target=1, edge_attr=weight_col, create_using=nx.DiGraph)
            A = nx.to_numpy_array(G, weight=weight_col).T
            bin_method = "disparity"
        elif graph_name == "caribbean":
            A_raw = np.genfromtxt(base_path / "foodweb_caribbean" / "FW_008.csv", delimiter=",")
            A_raw[np.isnan(A_raw)] = 0
            if A_raw.shape[0] != A_raw.shape[1]:
                size = max(A_raw.shape)
                A = np.zeros((size, size))
                A[:A_raw.shape[0], :A_raw.shape[1]] = A_raw
            else:
                A = A_raw
            bin_method = "disparity"
        elif graph_name == "dolphins":
            df = pd.read_csv(base_path / "dolphins" / "edges.csv", sep=None, engine='python')
            col1, col2 = df.columns[0], df.columns[1]
            G = nx.from_pandas_edgelist(df, source=col1, target=col2, create_using=nx.Graph)
            A = nx.to_numpy_array(G)
            bin_method = "threshold"

    elif category == "metabolic":
        if graph_name == "celegans_metabolic":
            A = nx.to_numpy_array(nx.read_pajek(base_path / "celegans_metabolic.net"))
            bin_method = "threshold"
        elif graph_name == "gut":
            mat = scipy.io.loadmat(base_path / "gut.mat")
            keys = [k for k in mat.keys() if not k.startswith('_')]
            A = mat[keys[0]]
            if scipy.sparse.issparse(A):
                A = A.toarray()
            bin_method = "disparity" 
        elif graph_name == "kegg_metabolic_mge":
            df = pd.read_csv(base_path / "kegg_metabolic_mge" / "edges.csv")
            G = nx.from_pandas_edgelist(df, source=df.columns[0], target=df.columns[1], create_using=nx.DiGraph)
            A = nx.to_numpy_array(G)
            bin_method = "threshold"
        elif graph_name == "malaria_hvr1":
            df = pd.read_csv(base_path / "malaria_hvr1.txt", sep=None, engine='python', header=None, comment='%')
            weight_col = 2 if df.shape[1] > 2 else None
            G = nx.from_pandas_edgelist(df, source=df.columns[0], target=df.columns[1], edge_attr=weight_col, create_using=nx.DiGraph)
            A = nx.to_numpy_array(G, weight=weight_col)
            bin_method = "density"

    elif category == "social":
        bin_method = "threshold"
        if graph_name == "jazz_collab":
            G = nx.Graph()
            with open(base_path / "jazz.net", 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                        G.add_edge(int(parts[0]), int(parts[1]))
            A = nx.to_numpy_array(G)
        elif graph_name == "residence_hall":
            df = pd.read_csv(base_path / "residence_hall" / "out.moreno_oz_oz", sep=r'\s+', header=None, comment='%')
            G = nx.from_pandas_edgelist(df, source=0, target=1, create_using=nx.DiGraph)
            A = nx.to_numpy_array(G)
        elif graph_name == "lazega_firm":
            df = pd.read_csv(base_path / "lazega_firm" / "Lazega-Law-Firm_multiplex.edges", sep=r'\s+', header=None, comment='%')
            G = nx.from_pandas_edgelist(df, source=1, target=2, create_using=nx.DiGraph)
            A = nx.to_numpy_array(G)
        elif graph_name == "CKM_physicians":
            df = pd.read_csv(base_path / "CKM_physicians" / "CKM-Physicians-Innovation_multiplex.edges", sep=r'\s+', header=None, comment='%')
            G = nx.from_pandas_edgelist(df, source=1, target=2, create_using=nx.DiGraph)
            A = nx.to_numpy_array(G)

    elif category == "transport":
        bin_method = "threshold"
        if graph_name == "london_transport":
            with zipfile.ZipFile(base_path / "London_Multiplex_Transport.zip", 'r') as z:
                edge_files = [f for f in z.namelist() if f.endswith('.edges') and '__MACOSX' not in f and not f.startswith('.')]
                with z.open(edge_files[0]) as f:
                    df = pd.read_csv(f, sep=None, engine='python', header=None, comment='%')
                    s, t = (1, 2) if len(df.columns) >= 4 else (0, 1)
                    G = nx.from_pandas_edgelist(df, source=s, target=t, create_using=nx.DiGraph)
                    A = nx.to_numpy_array(G)
        elif graph_name == "eu_airlines":
            with zipfile.ZipFile(base_path / "EUAir_Multiplex_Transport.zip", 'r') as z:
                edge_files = [f for f in z.namelist() if f.endswith('.edges') and '__MACOSX' not in f and not f.startswith('.')]
                with z.open(edge_files[0]) as f:
                    df = pd.read_csv(f, sep=None, engine='python', header=None, comment='%')
                    s, t = (1, 2) if len(df.columns) >= 4 else (0, 1)
                    G = nx.from_pandas_edgelist(df, source=s, target=t, create_using=nx.DiGraph)
                    A = nx.to_numpy_array(G)
        elif graph_name == "euroroad":
            df = pd.read_csv(base_path / "subelj_euroroad" / "out.subelj_euroroad_euroroad", sep=r'\s+', header=None, comment='%')
            G = nx.from_pandas_edgelist(df, source=0, target=1, create_using=nx.DiGraph)
            A = nx.to_numpy_array(G)
        elif graph_name == "us_air_traffic":
            df = pd.read_csv(base_path / "us_air_traffic" / "edges.csv", on_bad_lines='skip', low_memory=False)
            G = nx.from_pandas_edgelist(df, source=df.columns[0], target=df.columns[1])
            G = nx.Graph(G)
            A = nx.to_numpy_array(G)

    elif category == "power":
        bin_method = "threshold"

        file_map = {
            "ieee118": ("ieee118cdf.net", "cdf"),
            "ieee300": ("ieee300cdf.net", "cdf"),
            "hawaii_synthetic": ("hawaii_synthetic.net", "pajek"),
            "ACTIVSg200": ("ACTIVSg200.net", "pajek")
        }
        
        filename, fmt = file_map.get(graph_name, (f"{graph_name}.net", "pajek"))
        file_path = base_path / filename
        
        if not file_path.exists() and fmt == "cdf":
            fallback_path = base_path / f"{graph_name}cdf.txt"
            if fallback_path.exists():
                file_path = fallback_path
                
        if not file_path.exists():
            raise FileNotFoundError(f"Fichier introuvable : {file_path}")
            
        if fmt == "cdf":
            G = nx.Graph()
            with open(file_path, 'r') as f:
                in_branch_section = False
                for line in f:
                    if 'BRANCH DATA FOLLOWS' in line:
                        in_branch_section = True
                        continue
                    if in_branch_section:
                        if '-999' in line[:6]:
                            break
                        parts = line.split()
                        if len(parts) >= 2:
                            try:
                                u, v = int(parts[0]), int(parts[1])
                                G.add_edge(u, v)
                            except ValueError:
                                continue
        else:
            G = nx.read_pajek(file_path)
            
        G = nx.Graph(G)
        A = nx.to_numpy_array(G)

    if A is None:
        raise ValueError(f"Réseau {graph_name} non trouvé.")
        
    A_raw = A.copy()
    A_bin = binarize_matrix(A_raw, method=bin_method, target_density=density)
    
    return A_raw, A_bin, bin_method
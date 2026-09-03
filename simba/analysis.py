
import numpy as np
from tqdm import tqdm
import os
import h5py
import datetime
import json
import re
from . import functions_FC as fc


def _ensure_parent_dir(path: str) -> None:
    out_dir = os.path.dirname(os.fspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)


def resolve_legacy_path(path, preferred_exts=(".npz", ".npy")):
    """Return an existing path, trying legacy extensions if needed.

    If `path` exists, returns it.
    Otherwise, tries swapping/adding extensions in `preferred_exts` using the same stem.
    """

    p = os.fspath(path)
    if os.path.exists(p):
        return p

    root, ext = os.path.splitext(p)
    # If no extension was provided, try preferred extensions.
    if ext == "":
        for e in preferred_exts:
            cand = root + e
            if os.path.exists(cand):
                return cand
        return p

    # If an extension was provided but file doesn't exist, try other extensions.
    for e in preferred_exts:
        cand = root + e
        if os.path.exists(cand):
            return cand
    return p


def save_npz(*args, **kwargs):
    """
    DEPRECATED: HDF5 is now enforced.
    """
    raise NotImplementedError("save_npz is disabled. Use save_hdf5_atomic instead.")


def load_npz_or_npy(path, allow_pickle=True):
    """Load either an NPZ or NPY file, with legacy fallback.

    - If NPZ: returns a dict-like NpzFile object (you can do dat["key"]).
    - If NPY: returns the loaded numpy array.
    """

    path2 = resolve_legacy_path(path)
    _, ext = os.path.splitext(path2)
    ext = ext.lower()
    if ext == ".npz":
        return np.load(path2, allow_pickle=allow_pickle)
    if ext == ".npy":
        return np.load(path2, allow_pickle=allow_pickle)
    # Unknown extension: try NPZ then NPY
    for e in (".npz", ".npy"):
        cand = path2 + e
        if os.path.exists(cand):
            return np.load(cand, allow_pickle=allow_pickle)
    raise FileNotFoundError(path2)


def load_array_compat(path, key=None, allow_pickle=True):
    """Load a matrix/array saved as either .npy or .npz.

    If loading from .npz:
      - If key is provided, returns that entry.
      - Else if there is exactly one array, returns it.
      - Else raises a KeyError to avoid ambiguity.
    """

    obj = load_npz_or_npy(path, allow_pickle=allow_pickle)
    if isinstance(obj, np.ndarray):
        return obj

    # NPZ case
    if key is not None:
        return np.asarray(obj[key])

    keys = list(obj.files)
    if len(keys) == 1:
        return np.asarray(obj[keys[0]])
    raise KeyError(f"Multiple arrays in NPZ ({keys}); pass key=")


def save_hdf5_or_json_atomic(path, dictionary):
    """Atomically save a dict to HDF5 using the existing HDF5+JSON convention.

    Uses a temporary file + os.replace for atomicity.
    """

    path = os.fspath(path)
    _ensure_parent_dir(path)
    tmp_path = path + ".tmp"
    save_hdf5_or_json(tmp_path, dictionary)
    os.replace(tmp_path, path)
    return path


def save_hdf5_atomic(path, dictionary):
    """Atomically save a dict of array-like datasets to HDF5."""

    path = os.fspath(path)
    _ensure_parent_dir(path)
    tmp_path = path + ".tmp"
    save_hdf5(tmp_path, dictionary)
    os.replace(tmp_path, path)
    return path


def load_hdf5_or_legacy(path, preferred_exts=(".hdf5", ".h5", ".npz", ".npy"), allow_pickle=True):
    """Load an HDF5 (preferred) or legacy NPZ/NPY file.

    Returns:
      - dict for HDF5/NPZ
      - np.ndarray for NPY
    """

    p = os.fspath(path)
    if os.path.exists(p):
        resolved = p
    else:
        root, _ext = os.path.splitext(p)
        resolved = None
        for e in preferred_exts:
            cand = root + e
            if os.path.exists(cand):
                resolved = cand
                break
        if resolved is None:
            resolved = p

    _root, ext = os.path.splitext(resolved)
    ext = ext.lower()
    if ext in (".hdf5", ".h5"):
        return load_hdf5_json_v2(resolved)
    if ext == ".npz":
        dat = np.load(resolved, allow_pickle=allow_pickle)
        return {k: dat[k] for k in dat.files}
    if ext == ".npy":
        return np.load(resolved, allow_pickle=allow_pickle)
    raise FileNotFoundError(resolved)


def normalize_params_payload(params_obj):
    """Normalize the 'params' payload loaded from simulation files.

    Depending on how the HDF5 attrs were saved/loaded, params can be a dict,
    a 0-d numpy array containing an object, bytes, or a string representation.
    This helper tries to convert it into a plain Python dict.
    """

    if isinstance(params_obj, dict):
        return dict(params_obj)

    if isinstance(params_obj, np.ndarray) and params_obj.shape == ():
        try:
            return normalize_params_payload(params_obj.item())
        except Exception:
            return {}

    if isinstance(params_obj, (bytes, bytearray)):
        try:
            params_obj = params_obj.decode("utf-8")
        except Exception:
            params_obj = params_obj.decode(errors="ignore")

    if isinstance(params_obj, str):
        s = params_obj.strip()
        if not s:
            return {}

        # 1) JSON
        try:
            out = json.loads(s)
            if isinstance(out, dict):
                return dict(out)
        except Exception:
            pass

        # 2) Python literal
        try:
            import ast

            out = ast.literal_eval(s)
            if isinstance(out, dict):
                return dict(out)
        except Exception:
            pass

        # 3) Safe eval with numpy types (last resort)
        safe_globals = {
            "__builtins__": {},
            "np": np,
            "array": np.array,
            "float32": np.float32,
            "float64": np.float64,
            "int64": np.int64,
            "int32": np.int32,
            "None": None,
            "True": True,
            "False": False,
        }
        try:
            out = eval(s, safe_globals, {})
            if isinstance(out, dict):
                return dict(out)
        except Exception:
            # 4) Minimal regex-based salvage for common keys
            wanted_keys = {
                "seed": int,
                "n_omega": int,
                "n_theta0": int,
                "n_theta_0": int,
                "dt": float,
                "t_final": float,
                "t_start": float,
                "tau": float,
                "rtol": float,
                "atol": float,
                "currents_mean": float,
                "currents_std": float,
                "stats_sample_perc": float,
                "integrator": str,
                "method": str,
                "scipy_method": str,
                "FC_method": str,
                "currents_law": str,
                "x0_law": str,
                "reset_currents_at_each_sim": bool,
                "stats": bool,
                "use_torch": bool,
            }

            out_params = {}

            def _parse_bool(txt):
                return txt.strip() == "True"

            for key, caster in wanted_keys.items():
                m = re.search(rf"['\"]{re.escape(key)}['\"]\s*:\s*([^,}}]+)", s)
                if not m:
                    continue
                raw = m.group(1).strip()
                raw = re.sub(r"^(?:np\.)?(?:float64|float32|int64|int32)\((.*)\)$", r"\1", raw).strip()

                if caster is str:
                    raw2 = raw.strip()
                    if (raw2.startswith("'") and raw2.endswith("'")) or (raw2.startswith('"') and raw2.endswith('"')):
                        raw2 = raw2[1:-1]
                    out_params[key] = raw2
                elif caster is bool:
                    out_params[key] = _parse_bool(raw)
                else:
                    try:
                        out_params[key] = caster(raw)
                    except Exception:
                        pass

            return out_params

        return {}

    # Fallback for mapping-like objects
    if hasattr(params_obj, "items"):
        try:
            return dict(params_obj.items())
        except Exception:
            return {}

    try:
        return dict(params_obj)
    except Exception:
        return {}

def progress_bar(iterable, show_progress=True):
    """
    Return a tqdm progress wrapper when show_progress is True.
    """

    if show_progress:
        return tqdm(iterable)
    else:
        return iterable
    
def do_nothing():
    """
    No-op helper used to ignore non-critical exceptions.
    """
    pass

def create_folder(path):
    """
    Create a folder if it does not already exist.
    """

    try:
        os.mkdir(path)
    except OSError as error:
        do_nothing()

def fill_index(id):
    """
    Return a zero-padded string for one-digit indices.
    """

    if len(str(id)) == 1:
        return "0" + str(id)
    else:
        return str(id)
    
def get_date():
    """
    Return today's date formatted as YYYYMMDD.
    """

    date_brute = datetime.datetime.now()
    AAAAMMJJ = str(date_brute).replace("-", "")[0:8]

    return AAAAMMJJ

def identify_files(path, keywords=None, exclude=None):
    """
    Return files in a folder that include all keywords and no excluded tokens.
    """

    items = os.listdir(path)
    if keywords is None:
        keywords = []
    if exclude is None:
        exclude = []
    files = []
    for item in items:
        if all(keyword in item for keyword in keywords):
            if any(excluded in item for excluded in exclude):
                pass
            else:
                files.append(item)

    files.sort()
    return files

def load_hdf5_json(path):
    """
    Load an HDF5 file into a dictionary.
    Datasets are loaded as arrays and attributes are JSON-decoded when possible.
    """

    data = {}
    with h5py.File(path, 'r') as file:
        for dataset in file.keys():
            data[dataset] = np.array(file[dataset])
        for attr in file.attrs:
            try:
                data[attr] = json.loads(file.attrs[attr])
            except Exception:
                data[attr] = file.attrs[attr]

    return data


def load_hdf5_json_v2(path):
    """
    Load an HDF5 file into a dictionary with robust attribute parsing.
    Numeric lists are converted back to NumPy arrays when possible.
    """

    def _convert(obj):
        # Recursively convert nested lists and dicts.
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            converted = [_convert(v) for v in obj]
            # Convert pure numeric lists to NumPy arrays.
            if converted and all(isinstance(x, (int, float, complex, np.integer, np.floating, np.complexfloating)) for x in converted):
                try:
                    return np.array(converted)
                except Exception:
                    return converted
            return converted
        return obj

    data = {}
    with h5py.File(path, 'r') as file:
        for dataset in file.keys():
            data[dataset] = np.array(file[dataset])

        for attr in file.attrs:
            raw = file.attrs[attr]
            # Decode bytes to UTF-8 text.
            if isinstance(raw, bytes):
                raw = raw.decode('utf-8', errors='ignore')

            # If text, attempt parsing in descending safety order.
            if isinstance(raw, str):
                parsed = None
                # 1) JSON decode.
                try:
                    parsed = json.loads(raw)
                    parsed = _convert(parsed)
                except Exception:
                    # 2) Safe eval with restricted globals.
                    try:
                        safe_globals = {"np": np, "complex": complex, "array": np.array, "__builtins__": {}}
                        parsed = eval(raw, safe_globals, {})
                    except Exception:
                        # 3) Keep original raw string.
                        parsed = raw
                data[attr] = parsed
            else:
                data[attr] = raw

    return data


def save_hdf5_or_json(path, dictionary):
    """
    Save a dictionary to HDF5.
    Arrays and numeric lists are stored as datasets, other objects as JSON attrs.
    """

    file = h5py.File(path, 'w')
    for key, value in dictionary.items():
        # Save arrays or numeric lists as datasets.
        if isinstance(value, (np.ndarray, list)) and (np.array(value).dtype.kind in 'iufc'):
            file.create_dataset(key, data=value)
        # Save complex objects as JSON attributes.
        else:
            try:
                file.attrs[key] = json.dumps(value)
            except Exception:
                file.attrs[key] = str(value)

    file.close()


def load_hdf5(path):
    """
    Load datasets from an HDF5 file into a plain dictionary.
    This helper does not deserialize complex JSON attributes.
    """

    data = {}
    file = h5py.File(path, 'r')
    for dataset in file.keys():
        data[dataset] = np.array(file[dataset])
    file.close()
    return data

def save_hdf5(path, dictionary):
    """
    Save a dictionary to HDF5 datasets only.
    This helper is intended for array-like values.
    """

    datasets = list(dictionary.keys())
    file = h5py.File(path, 'w')
    for dataset in datasets:
        file.create_dataset(dataset, data=dictionary[dataset])
    file.close()


def extract_statistics(data, stats_to_extract=["ev_maxRe_g", "ev_maxRe_q", "ev_maxRe_l"]):
    """
    Extract selected statistics from simulation outputs.
    """ 

    n_sweep = len(data)
    n_coupling = data[0]["coupling"].shape[0]
    n_sims = data[0]["fc"].shape[1]

    stats_out = {}
    for stat in stats_to_extract:
        stats_sweep_stack = []

        for sweep in range(n_sweep):
            stats_coupling_stack = []
            for i in range(n_coupling):
                stats_nsims_stack = []
                for j in range(n_sims):
                    extracted_stat = data[sweep]["stats"][i][j][stat]
                    stats_nsims_stack.append(extracted_stat)

                stats_coupling_stack.append(stats_nsims_stack)
            stats_sweep_stack.append(stats_coupling_stack)

        # Normalize output key names.
        if stat.endswith("_g") or stat.endswith("_q") or stat.endswith("_l"):
            key = stat[-1]
        else:
            key = stat

        stats_out[key] = np.array(stats_sweep_stack)

    return stats_out

def process_kuramoto_data(data, SC, n_omega=None, n_theta0=None):
    """
    Process Kuramoto simulation outputs.
    Builds FC means and FC-SC correlation summaries across sweeps and couplings.
    
    Args:
        data (list): List of simulation dictionaries.
        SC (np.ndarray): Structural connectivity matrix.
        n_omega (int, optional): Number of frequency realizations.
        n_theta0 (int, optional): Number of initial conditions per realization.
        
    Returns:
        tuple: (mean_corr_vec, std_corr_vec, FC_stack, corr_vec_stack)
            - mean_corr_vec (np.ndarray): Mean correlation over sweeps.
            - std_corr_vec (np.ndarray): Correlation standard deviation over sweeps.
            - FC_stack (np.ndarray): Mean FC matrices per sweep and coupling.
            - corr_vec_stack (np.ndarray): Correlation vectors per sweep and coupling.
    """
    
    # Resolve n_omega and n_theta0 from payload when not provided.
    if len(data) == 0:
        raise ValueError("Data list is empty.")
        
    params = data[0]["params"]
    
    # Parse parameters if needed.
    parsed_n_omega = None
    parsed_n_theta0 = None

    # Case A: params is already a dictionary.
    if isinstance(params, dict):
        parsed_n_omega = params.get("n_omega")
        parsed_n_theta0 = params.get("n_theta0")

    # Case B: params is a string (common in HDF5 attrs).
    elif isinstance(params, str):
        # Method 1: regex extraction.
        try:
            n_omega_match = re.search(r"['\"]n_omega['\"]\s*:\s*(\d+)", params)
            if n_omega_match:
                parsed_n_omega = int(n_omega_match.group(1))
                
            n_theta0_match = re.search(r"['\"]n_theta0['\"]\s*:\s*(\d+)", params)
            if n_theta0_match:
                parsed_n_theta0 = int(n_theta0_match.group(1))
        except Exception:
            pass

        # Method 2: safe eval fallback.
        if parsed_n_omega is None or parsed_n_theta0 is None:
            try:
                def safe_array(*args, **kwargs):
                    kwargs.pop('shape', None)
                    try:
                        return np.array(*args, **kwargs)
                    except ValueError:
                        return np.array(*args, dtype=object, **kwargs)

                safe_globals = {"array": safe_array, "float32": np.float32, "int64": np.int64, "np": np}
                params_dict = eval(params, safe_globals)
                if isinstance(params_dict, dict):
                    if parsed_n_omega is None: parsed_n_omega = params_dict.get("n_omega")
                    if parsed_n_theta0 is None: parsed_n_theta0 = params_dict.get("n_theta0")
            except Exception:
                pass

    # Priority: function args, then parsed values, then default 1.
    final_n_omega = n_omega if n_omega is not None else (parsed_n_omega if parsed_n_omega is not None else 1)
    final_n_theta0 = n_theta0 if n_theta0 is not None else (parsed_n_theta0 if parsed_n_theta0 is not None else 1)
    
    print(f"Processing with n_omega={final_n_omega}, n_theta0={final_n_theta0}")

    # Compute FC means and correlations.
    corr_vec_stack = []
    FC_stack = []

    for j in range(len(data)):
        raw_fc = data[j]["fc"]
        
        if final_n_omega > 1 and final_n_theta0 > 1:
            # Reshape to (n_coupling, n_omega, n_theta0, N, N).
            try:
                shape = raw_fc.shape
                # Validate shape before reshape.
                if shape[1] == final_n_omega * final_n_theta0:
                    reshaped_fc = raw_fc.reshape(shape[0], final_n_omega, final_n_theta0, shape[2], shape[3])
                    
                    # 1) Average over initial conditions.
                    fc_phase_avg = np.mean(reshaped_fc, axis=2)
                    
                    # 2) Average over frequency realizations.
                    FC = np.mean(fc_phase_avg, axis=1)
                else:
                    print(f"Warning: incompatible reshape dimensions ({shape[1]} != {final_n_omega}*{final_n_theta0}). Using standard mean.")
                    FC = np.mean(raw_fc, axis=1)
            except Exception as e:
                print(f"Warning: reshape or averaging failed ({e}). Using standard mean.")
                FC = np.mean(raw_fc, axis=1)
        else:
            FC = np.mean(raw_fc, axis=1)
            
        FC_stack.append(FC)
        # Compute correlation for each coupling value.
        corr_vec_stack.append([fc.correlate_matrices(SC, FC[i]) for i in range(FC.shape[0])])

    corr_vec_stack = np.array(corr_vec_stack)
    FC_stack = np.array(FC_stack)
    
    mean_corr_vec = np.mean(corr_vec_stack, axis=0)
    std_corr_vec = np.std(corr_vec_stack, axis=0)
    
    return mean_corr_vec, std_corr_vec, FC_stack, corr_vec_stack
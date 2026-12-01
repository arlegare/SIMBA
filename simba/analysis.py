
import ast
import datetime
import json
import os
import re
import h5py
import numpy as np
from tqdm import tqdm
from . import functions_FC as fc


def _ensure_parent_dir(path: str) -> None:
    """Ensure that the parent directory of the target file path exists."""
    out_dir = os.path.dirname(os.fspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

def _json_default(obj):
    """JSON serializer fallback for NumPy scalars, arrays, and complex numbers."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (complex, np.complexfloating)):
        return {"__complex__": True, "real": float(obj.real), "imag": float(obj.imag)}
    return str(obj)


def resolve_legacy_path(path, preferred_exts=(".npz", ".npy")):
    """
    Return an existing file path, probing legacy extensions if needed.

    If `path` exists on disk, return it directly. Otherwise, try appending or
    substituting the extensions listed in `preferred_exts`.
    """
    p = os.fspath(path)
    if os.path.exists(p):
        return p

    root, ext = os.path.splitext(p)
    if ext == "":
        for e in preferred_exts:
            cand = root + e
            if os.path.exists(cand):
                return cand
        return p

    for e in preferred_exts:
        cand = root + e
        if os.path.exists(cand):
            return cand
    return p


def save_npz(*args, **kwargs):
    """
    DEPRECATED: HDF5 storage is enforced across the simulation suite.
    """
    raise NotImplementedError("save_npz is disabled. Use save_hdf5_atomic instead.")


def load_npz_or_npy(path, allow_pickle=True):
    """
    Load either an NPZ or NPY file, with legacy extension fallback.

    - If NPZ: returns a dict-like NpzFile object.
    - If NPY: returns the loaded NumPy array.
    """
    path2 = resolve_legacy_path(path)
    _, ext = os.path.splitext(path2)
    ext = ext.lower()
    if ext in (".npz", ".npy"):
        return np.load(path2, allow_pickle=allow_pickle)

    for e in (".npz", ".npy"):
        cand = path2 + e
        if os.path.exists(cand):
            return np.load(cand, allow_pickle=allow_pickle)
    raise FileNotFoundError(path2)


def load_array_compat(path, key=None, allow_pickle=True):
    """
    Load a single matrix or array saved as either .npy or .npz.

    When loading from an .npz archive:
      - If `key` is specified, return that entry and close the archive.
      - Otherwise, if the archive contains a single entry, return it.
      - Otherwise, raise a KeyError to prevent ambiguity.
    """
    obj = load_npz_or_npy(path, allow_pickle=allow_pickle)
    if isinstance(obj, np.ndarray):
        return obj

    try:
        if key is not None:
            return np.asarray(obj[key])
        keys = list(obj.files)
        if len(keys) == 1:
            return np.asarray(obj[keys[0]])
        raise KeyError(f"Multiple arrays in NPZ ({keys}); specify 'key='.")
    finally:
        if hasattr(obj, "close"):
            obj.close()


def save_hdf5_or_json_atomic(path, dictionary):
    """
    Atomically save a dictionary to an HDF5 file using the hybrid dataset/JSON-attribute convention.
    Writes to a temporary file first and replaces the target path upon completion.
    """
    path = os.fspath(path)
    _ensure_parent_dir(path)
    tmp_path = path + ".tmp"
    try:
        save_hdf5_or_json(tmp_path, dictionary)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    return path


def save_hdf5_atomic(path, dictionary):
    """
    Atomically save a dictionary of array-like datasets to an HDF5 file.
    """
    path = os.fspath(path)
    _ensure_parent_dir(path)
    tmp_path = path + ".tmp"
    try:
        save_hdf5(tmp_path, dictionary)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    return path


def load_hdf5_or_legacy(
    path, preferred_exts=(".hdf5", ".h5", ".npz", ".npy"), allow_pickle=True
):
    """
    Load an HDF5 file (preferred) or fall back to legacy NPZ/NPY formats.

    Returns:
      - dict for HDF5 and NPZ files
      - np.ndarray for NPY files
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
        with np.load(resolved, allow_pickle=allow_pickle) as dat:
            return {k: np.asarray(dat[k]) for k in dat.files}
    if ext == ".npy":
        return np.load(resolved, allow_pickle=allow_pickle)
    raise FileNotFoundError(resolved)


def normalize_params_payload(params_obj):
    """
    Normalize the 'params' payload loaded from simulation files into a standard Python dict.
    Handles dictionaries, 0D object arrays, UTF-8 bytes, JSON strings, and stringified dicts.
    """
    if isinstance(params_obj, dict):
        return dict(params_obj)

    if isinstance(params_obj, np.ndarray) and params_obj.shape == ():
        try:
            return normalize_params_payload(params_obj.item())
        except Exception:
            return {}

    if isinstance(params_obj, (bytes, bytearray, np.bytes_)):
        try:
            params_obj = params_obj.decode("utf-8")
        except Exception:
            params_obj = params_obj.decode(errors="ignore")

    if isinstance(params_obj, str):
        s = params_obj.strip()
        if not s:
            return {}

        # 1) Standard JSON decoding
        try:
            out = json.loads(s)
            if isinstance(out, dict):
                return dict(out)
        except Exception:
            pass

        # 2) Safe Python literal evaluation
        try:
            out = ast.literal_eval(s)
            if isinstance(out, dict):
                return dict(out)
        except Exception:
            pass

        # 3) Restricted evaluation with NumPy types
        def _safe_array(*args, **kwargs):
            kwargs.pop("shape", None)
            try:
                return np.array(*args, **kwargs)
            except ValueError:
                return np.array(*args, dtype=object, **kwargs)

        safe_globals = {
            "__builtins__": {},
            "np": np,
            "array": _safe_array,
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
            # 4) Regex-based extraction for scalar simulation parameters
            wanted_keys = {
                "seed": int,
                "batch_size": int,
                "n_sims": int,
                "n_omega": int,
                "n_theta0": int,
                "n_theta_0": int,
                "coupling": float,
                "dt": float,
                "t_final": float,
                "t_start": float,
                "tau": float,
                "rtol": float,
                "atol": float,
                "currents_mean": float,
                "currents_std": float,
                "currents_clip_factor": float,
                "x0_mean": float,
                "x0_std": float,
                "x0_clip_factor": float,
                "stats_sample_perc": float,
                "integrator": str,
                "method": str,
                "scipy_method": str,
                "FC_method": str,
                "currents_law": str,
                "x0_law": str,
                "reset_currents_at_each_sim": bool,
                "stats": bool,
                "compute_stats": bool,
                "use_sparse": bool,
                "use_torch": bool,
            }

            out_params = {}

            for key, caster in wanted_keys.items():
                m = re.search(rf"['\"]{re.escape(key)}['\"]\s*:\s*([^,}}]+)", s)
                if not m:
                    continue
                raw = m.group(1).strip()
                if raw == "None":
                    out_params[key] = None
                    continue
                raw = re.sub(
                    r"^(?:np\.)?(?:float64|float32|int64|int32)\((.*)\)$", r"\1", raw
                ).strip()

                if caster is str:
                    raw2 = raw.strip()
                    if (raw2.startswith("'") and raw2.endswith("'")) or (
                        raw2.startswith('"') and raw2.endswith('"')
                    ):
                        raw2 = raw2[1:-1]
                    out_params[key] = raw2
                elif caster is bool:
                    out_params[key] = raw.strip() == "True"
                else:
                    try:
                        out_params[key] = caster(raw)
                    except Exception:
                        pass

            return out_params

        return {}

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
    Wrap an iterable with tqdm when show_progress is True.
    """
    if show_progress:
        return tqdm(iterable)
    return iterable


def do_nothing():
    """
    No-op helper used for backward compatibility.
    """
    pass


def create_folder(path):
    """
    Create a directory (and any necessary parent directories) if it does not already exist.
    """
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        do_nothing()


def fill_index(idx):
    """
    Return a zero-padded string for single-digit indices.
    """
    s = str(idx)
    return "0" + s if len(s) == 1 else s


def get_date():
    """
    Return the current date formatted as YYYYMMDD.
    """
    return datetime.datetime.now().strftime("%Y%m%d")


def identify_files(path, keywords=None, exclude=None):
    """
    Return sorted filenames in `path` that contain all `keywords` and none of `exclude`.
    """
    items = os.listdir(path)
    if keywords is None:
        keywords = []
    if exclude is None:
        exclude = []

    files = [
        item
        for item in items
        if all(kw in item for kw in keywords)
        and not any(ex in item for ex in exclude)
    ]
    files.sort()
    return files


def load_hdf5_json(path):
    """
    Load an HDF5 file into a dictionary.
    Datasets are loaded as NumPy arrays and attributes are JSON-decoded when possible.
    """
    data = {}
    with h5py.File(path, "r") as file:
        for dataset in file.keys():
            data[dataset] = np.array(file[dataset])
        for attr in file.attrs:
            raw = file.attrs[attr]
            if isinstance(raw, (bytes, bytearray, np.bytes_)):
                raw = raw.decode("utf-8", errors="ignore")
            try:
                data[attr] = json.loads(raw)
            except Exception:
                data[attr] = raw

    return data


def load_hdf5_json_v2(path):
    """
    Load an HDF5 file into a dictionary with recursive attribute parsing.
    Pure numeric lists inside attributes are converted back to NumPy arrays.
    """

    def _convert(obj):
        if isinstance(obj, dict):
            if obj.get("__complex__") is True and "real" in obj and "imag" in obj:
                return complex(obj["real"], obj["imag"])
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            converted = [_convert(v) for v in obj]
            if converted and all(
                isinstance(
                    x,
                    (
                        int,
                        float,
                        complex,
                        np.integer,
                        np.floating,
                        np.complexfloating,
                    ),
                )
                and not isinstance(x, bool)
                for x in converted
            ):
                try:
                    return np.array(converted)
                except Exception:
                    return converted
            return converted
        return obj

    data = {}
    with h5py.File(path, "r") as file:
        for dataset in file.keys():
            data[dataset] = np.array(file[dataset])

        for attr in file.attrs:
            raw = file.attrs[attr]
            if isinstance(raw, (bytes, bytearray, np.bytes_)):
                raw = raw.decode("utf-8", errors="ignore")

            if isinstance(raw, str):
                parsed = None
                try:
                    parsed = json.loads(raw)
                    parsed = _convert(parsed)
                except Exception:
                    try:
                        safe_globals = {
                            "np": np,
                            "complex": complex,
                            "array": np.array,
                            "__builtins__": {},
                        }
                        parsed = eval(raw, safe_globals, {})
                    except Exception:
                        parsed = raw
                data[attr] = parsed
            else:
                data[attr] = raw

    return data


def save_hdf5_or_json(path, dictionary):
    """
    Save a dictionary to an HDF5 file.
    Homogeneous numeric/boolean arrays and lists are stored as HDF5 datasets;
    other objects (dicts, strings, scalars, nested structures) are stored as JSON attributes.
    """
    with h5py.File(path, "w") as file:
        for key, value in dictionary.items():
            stored_as_dataset = False
            if isinstance(value, np.ndarray):
                if value.dtype.kind in "iufcb":
                    file.create_dataset(key, data=value)
                    stored_as_dataset = True
            elif isinstance(value, list) and len(value) > 0:
                try:
                    arr = np.asarray(value)
                    if arr.dtype.kind in "iufcb":
                        file.create_dataset(key, data=arr)
                        stored_as_dataset = True
                except Exception:
                    stored_as_dataset = False

            if not stored_as_dataset:
                try:
                    file.attrs[key] = json.dumps(value, default=_json_default)
                except Exception:
                    file.attrs[key] = str(value)


def load_hdf5(path):
    """
    Load all datasets from an HDF5 file into a dictionary (ignoring attributes).
    """
    data = {}
    with h5py.File(path, "r") as file:
        for dataset in file.keys():
            data[dataset] = np.array(file[dataset])
    return data


def save_hdf5(path, dictionary):
    """
    Save a dictionary of array-like objects as HDF5 datasets.
    """
    with h5py.File(path, "w") as file:
        for dataset, value in dictionary.items():
            file.create_dataset(dataset, data=value)


def extract_statistics(
    data, stats_to_extract=("ev_maxRe_g", "ev_maxRe_q", "ev_maxRe_l")
):
    """
    Extract selected summary statistics across sweeps, couplings, and realizations.
    """
    if not data:
        raise ValueError("Input data list is empty.")

    n_sweep = len(data)
    n_coupling = len(data[0]["coupling"])

    # Determine whether short suffixes ('g', 'q', 'l') are unique across requested keys
    short_keys = [
        s[-1] if (s.endswith("_g") or s.endswith("_q") or s.endswith("_l")) else s
        for s in stats_to_extract
    ]
    use_short_keys = len(set(short_keys)) == len(stats_to_extract)

    stats_out = {}
    for idx, stat in enumerate(stats_to_extract):
        stats_sweep_stack = []

        for sweep in range(n_sweep):
            stats_coupling_stack = []
            for i in range(n_coupling):
                sim_list = data[sweep]["stats"][i]
                stats_nsims_stack = [entry[stat] for entry in sim_list]
                stats_coupling_stack.append(stats_nsims_stack)
            stats_sweep_stack.append(stats_coupling_stack)

        key = short_keys[idx] if use_short_keys else stat
        stats_out[key] = np.array(stats_sweep_stack)

    return stats_out


def process_kuramoto_data(data, SC, n_omega=None, n_theta0=None):
    """
    Process Kuramoto simulation outputs across sweeps and coupling values.
    Supports both 4D unaveraged FC tensors (return_matrices=True) and
    3D pre-averaged FC tensors (return_matrices=False).

    Args:
        data (list): List of simulation dictionaries loaded via `load_data`.
        SC (np.ndarray): Structural connectivity matrix.
        n_omega (int, optional): Number of quenched frequency realizations.
        n_theta0 (int, optional): Number of initial phase realizations per frequency draw.

    Returns:
        tuple: (mean_corr_vec, std_corr_vec, FC_stack, corr_vec_stack)
    """
    if len(data) == 0:
        raise ValueError("Data list is empty.")

    params_dict = normalize_params_payload(data[0].get("params", {}))
    parsed_n_omega = params_dict.get("n_omega")
    parsed_n_theta0 = params_dict.get("n_theta0", params_dict.get("n_theta_0"))

    final_n_omega = (
        n_omega
        if n_omega is not None
        else (parsed_n_omega if parsed_n_omega is not None else 1)
    )
    final_n_theta0 = (
        n_theta0
        if n_theta0 is not None
        else (parsed_n_theta0 if parsed_n_theta0 is not None else 1)
    )

    print(f"Processing with n_omega={final_n_omega}, n_theta0={final_n_theta0}")

    corr_vec_stack = []
    FC_stack = []

    corr_fn = getattr(fc, "correlate_matrices", getattr(fc, "pearson_correlation", None))
    if corr_fn is None:
        raise AttributeError(
            "Module 'functions_FC' must provide 'correlate_matrices' or 'pearson_correlation'."
        )

    for j in range(len(data)):
        raw_fc = np.asarray(data[j]["fc"], dtype=float)

        if raw_fc.ndim == 3:
            # Already ensemble-averaged over realizations: shape (n_coupling, N, N)
            FC = raw_fc
        elif raw_fc.ndim == 4:
            # Unaveraged stack: shape (n_coupling, n_sims, N, N)
            if final_n_omega > 1 and final_n_theta0 > 1:
                shape = raw_fc.shape
                if shape[1] == final_n_omega * final_n_theta0:
                    reshaped_fc = raw_fc.reshape(
                        shape[0], final_n_omega, final_n_theta0, shape[2], shape[3]
                    )
                    fc_phase_avg = np.mean(reshaped_fc, axis=2)
                    FC = np.mean(fc_phase_avg, axis=1)
                else:
                    print(
                        f"Warning: incompatible reshape dimensions ({shape[1]} != {final_n_omega}*{final_n_theta0}). Using standard mean."
                    )
                    FC = np.mean(raw_fc, axis=1)
            else:
                FC = np.mean(raw_fc, axis=1)
        else:
            raise ValueError(f"Unexpected FC tensor dimensionality: {raw_fc.ndim}")

        FC_stack.append(FC)
        corr_vec_stack.append([corr_fn(SC, FC[i]) for i in range(FC.shape[0])])

    corr_vec_stack = np.asarray(corr_vec_stack, dtype=float)
    FC_stack = np.asarray(FC_stack, dtype=float)

    mean_corr_vec = np.mean(corr_vec_stack, axis=0)
    std_corr_vec = np.std(corr_vec_stack, axis=0)

    return mean_corr_vec, std_corr_vec, FC_stack, corr_vec_stack
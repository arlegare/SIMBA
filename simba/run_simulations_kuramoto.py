import copy
import json
import os
import numpy as np
from .dynamics import *
from . import analysis as an

try:
    from IPython.display import clear_output
except ImportError:
    def clear_output(*_args, **_kwargs):
        pass


def _get_model_name(model_class, params=None) -> str:
    """
    Resolve the lowercase model name from a Model subclass or instance.
    """
    if params is not None:
        try:
            instance = model_class(copy.deepcopy(params))
            if hasattr(instance, "name"):
                return str(instance.name).lower()
        except Exception:
            pass
    return getattr(model_class, "__name__", str(model_class)).lower()


# I) -- Global simulation sweeps --

def sweep_coupling(
    model_class,
    params,
    coupling_vec,
    n_sims,
    return_matrices=False,
    compute_stats=True,
    show_progress=True,
    show_inner_progress=False,
):
    """
    Run a coupling sweep for a given network dynamics model.
    """
    coupling_arr = np.asarray(coupling_vec, dtype=float)
    if coupling_arr.size == 0:
        raise ValueError("coupling_vec must contain at least one coupling value.")

    params_local = copy.deepcopy(params)
    params_local["coupling"] = float(coupling_arr[0])
    sim = model_class(params_local)

    FCs_out_stack = []
    stats_out_stack = []
    x0s_stack = []

    for coupling in an.progress_bar(coupling_arr, show_progress=show_progress):
        sim.coupling = float(coupling)
        if compute_stats:
            FCs_out, stats_out = sim.generate_FC(
                n_sims,
                return_matrices=return_matrices,
                compute_stats=True,
                show_progress=show_inner_progress,
            )
            stats_out_stack.append(stats_out)
        else:
            FCs_out = sim.generate_FC(
                n_sims,
                return_matrices=return_matrices,
                compute_stats=False,
                show_progress=show_inner_progress,
            )

        FCs_out_stack.append(FCs_out)

        if hasattr(sim, "saved_x0s") and sim.saved_x0s is not None:
            x0s_stack.append(sim.saved_x0s)

    results = {
        "model": sim.name,
        "params": params_local,
        "coupling": coupling_arr,
        "fc": np.asarray(FCs_out_stack, dtype=float),
        "stats": stats_out_stack,
        "seed": sim.seed,
        "omegas": sim.saved_omegas if hasattr(sim, "saved_omegas") else None,
        "x0s": np.asarray(x0s_stack) if len(x0s_stack) > 0 else None,
    }

    return results

def sweep_tfinal(
    model_class,
    params,
    t_final_vec,
    n_sims,
    return_matrices=False,
    compute_stats=True,
    show_progress=True,
    show_inner_progress=False,
):
    """
    Run an integration-horizon (t_final) sweep at fixed coupling strength.
    """
    t_final_arr = np.asarray(t_final_vec, dtype=float)
    if t_final_arr.size == 0:
        raise ValueError("t_final_vec must contain at least one time horizon value.")

    params_local = copy.deepcopy(params)
    params_local["t_final"] = float(t_final_arr[0])
    sim = model_class(params_local)

    FCs_out_stack = []
    stats_out_stack = []

    for tfin in an.progress_bar(t_final_arr, show_progress=show_progress):
        sim.t_final = float(tfin)
        sim.T = int(round(sim.t_final / sim.dt))
        if compute_stats:
            FCs_out, stats_out = sim.generate_FC(
                n_sims,
                return_matrices=return_matrices,
                compute_stats=True,
                show_progress=show_inner_progress,
            )
            stats_out_stack.append(stats_out)
        else:
            FCs_out = sim.generate_FC(
                n_sims,
                return_matrices=return_matrices,
                compute_stats=False,
                show_progress=show_inner_progress,
            )

        FCs_out_stack.append(FCs_out)

    results = {
        "model": sim.name,
        "params": params_local,
        "t_final": t_final_arr,
        "fc": np.asarray(FCs_out_stack, dtype=float),
        "stats": stats_out_stack,
        "seed": sim.seed,
    }
    return results


# II) -- Run and store a single sweep --

def run_single_sweep_coupling(
    model_class,
    base_params,
    coupling_vec,
    n_sims,
    return_matrices,
    compute_stats,
    sim_folder_specific,
    sweep_index,
    seed,
):
    """
    Execute and save a single coupling sweep to an HDF5 file.
    """
    params = copy.deepcopy(base_params)
    params["seed"] = int(seed)

    results = sweep_coupling(
        model_class, params, coupling_vec, n_sims, return_matrices, compute_stats
    )
    model_name = str(results.get("model", _get_model_name(model_class))).lower()

    sim_iteration_str = an.fill_index(sweep_index)
    file_name = f"{sim_iteration_str}_{model_name}_seed={seed}.hdf5"
    full_path = os.path.join(os.fspath(sim_folder_specific), file_name)

    an.save_hdf5_or_json_atomic(full_path, results)
    print("Saved", file_name)


def run_single_sweep_tfinal(
    model_class,
    base_params,
    t_final_vec,
    n_sims,
    return_matrices,
    compute_stats,
    sim_folder_specific,
    sweep_index,
    seed,
):
    """
    Execute and save a single t_final sweep to an HDF5 file.
    """
    params = copy.deepcopy(base_params)
    params["seed"] = int(seed)

    results = sweep_tfinal(
        model_class, params, t_final_vec, n_sims, return_matrices, compute_stats
    )
    model_name = str(results.get("model", _get_model_name(model_class))).lower()

    sim_iteration_str = an.fill_index(sweep_index)
    file_name = f"{sim_iteration_str}_{model_name}_tfinal_seed={seed}.hdf5"
    full_path = os.path.join(os.fspath(sim_folder_specific), file_name)

    an.save_hdf5_or_json_atomic(full_path, results)
    print("Saved", file_name)


def run_single_sweep_coupling_npz(*args, **kwargs):
    """
    DEPRECATED: Use `run_single_sweep_coupling_hdf5_compact` instead.
    This function is disabled to enforce HDF5 storage.
    """
    raise NotImplementedError(
        "run_single_sweep_coupling_npz is deprecated. "
        "Please use run_single_sweep_coupling_hdf5_compact (with .h5/.hdf5 extension) instead."
    )


def run_single_sweep_coupling_hdf5_compact(
    model_class,
    base_params,
    coupling_vec,
    n_sims,
    out_path,
    seed=None,
    return_matrices=False,
    compute_stats=False,
    overwrite=False,
):
    """
    Run a coupling sweep and store a compact HDF5 cache containing the ensemble-averaged FC.

    Saved fields:
      - coupling (dataset)
      - fc_mean (dataset)
      - seed (attribute)
      - model (attribute)
      - params_json (attribute)
    """
    out_path = os.fspath(out_path)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    def _resolve_existing_cache_path(p: str) -> str:
        if os.path.exists(p):
            return p
        root, _ext = os.path.splitext(p)
        for e in (".hdf5", ".h5", ".npz", ".npy"):
            cand = root + e
            if os.path.exists(cand):
                return cand
        return p

    resolved_path = _resolve_existing_cache_path(out_path)

    if os.path.exists(resolved_path) and (not overwrite):
        dat = an.load_hdf5_or_legacy(
            resolved_path,
            preferred_exts=(".hdf5", ".h5", ".npz", ".npy"),
            allow_pickle=True,
        )
        if isinstance(dat, np.ndarray):
            seed_val = None
            if seed is not None:
                seed_val = int(seed)
            elif isinstance(base_params, dict) and base_params.get("seed") is not None:
                try:
                    seed_val = int(base_params.get("seed"))
                except Exception:
                    seed_val = None
            return {
                "path": resolved_path,
                "cached": True,
                "coupling": np.asarray(coupling_vec, dtype=float),
                "fc_mean": np.asarray(dat, dtype=float),
                "seed": seed_val,
                "model": None,
            }

        coupling_loaded = dat.get("coupling", coupling_vec)
        fc_mean_loaded = dat.get("fc_mean")
        if fc_mean_loaded is None:
            raise KeyError(f"Missing 'fc_mean' in cache: {resolved_path}")

        return {
            "path": resolved_path,
            "cached": True,
            "coupling": np.asarray(coupling_loaded, dtype=float),
            "fc_mean": np.asarray(fc_mean_loaded, dtype=float),
            "seed": (
                int(dat.get("seed", -1)) if dat.get("seed", None) is not None else None
            ),
            "model": (
                str(dat.get("model")) if dat.get("model", None) is not None else None
            ),
        }

    params = copy.deepcopy(base_params)
    if seed is not None:
        params["seed"] = int(seed)

    results = sweep_coupling(
        model_class,
        params,
        coupling_vec,
        n_sims,
        return_matrices=return_matrices,
        compute_stats=compute_stats,
    )

    fc_out = np.asarray(results["fc"], dtype=float)
    if fc_out.ndim == 4:
        fc_mean = np.mean(fc_out, axis=1)
    elif fc_out.ndim == 3:
        fc_mean = fc_out
    else:
        raise ValueError(f"Unexpected fc array shape: {fc_out.shape}")

    model_name = str(results.get("model", _get_model_name(model_class))).lower()

    try:
        params_json = json.dumps(
            an.normalize_params_payload(params), default=an._json_default
        )
    except Exception:
        try:
            params_json = json.dumps(params, default=str)
        except Exception:
            params_json = str(params)

    if not (out_path.lower().endswith(".hdf5") or out_path.lower().endswith(".h5")):
        out_path = out_path + ".hdf5"

    an.save_hdf5_or_json_atomic(
        out_path,
        {
            "coupling": np.asarray(coupling_vec, dtype=float),
            "fc_mean": np.asarray(fc_mean, dtype=float),
            "seed": int(params.get("seed", -1)),
            "model": str(model_name),
            "params_json": params_json,
        },
    )

    return {
        "path": out_path,
        "cached": False,
        "coupling": np.asarray(coupling_vec, dtype=float),
        "fc_mean": np.asarray(fc_mean, dtype=float),
        "seed": int(params.get("seed", -1)),
        "model": str(model_name),
    }


# III) -- Automation of repeated simulation sweeps --

def run_simulations_coupling(
    sim_folder,
    model_class,
    params,
    coupling_vec,
    n_sims,
    return_matrices=True,
    compute_stats=True,
    initial_seed=42,
    sweep_n=10,
):
    """
    Run repeated independent coupling sweeps and store them in a dated batch folder.
    """
    params_local = copy.deepcopy(params)
    model_name = _get_model_name(model_class, params_local)
    model_dir = os.path.join(os.fspath(sim_folder), model_name)
    an.create_folder(model_dir)

    existing_batches = [
        d
        for d in an.identify_files(model_dir, keywords=[model_name])
        if os.path.isdir(os.path.join(model_dir, d))
    ]
    sim_id = len(existing_batches)
    sim_id_str = an.fill_index(sim_id)
    today = an.get_date()
    sim_folder_specific = os.path.join(model_dir, f"{sim_id_str}_{model_name}_{today}")
    an.create_folder(sim_folder_specific)

    for sweep_index in range(sweep_n):
        seed = int(initial_seed) + sweep_index
        params_local["seed"] = seed
        clear_output(wait=True)
        print(
            f"Running model {model_name} - sweep {sweep_index + 1} of {sweep_n} (coupling)"
        )
        run_single_sweep_coupling(
            model_class,
            params_local,
            coupling_vec,
            n_sims,
            return_matrices,
            compute_stats,
            sim_folder_specific,
            sweep_index,
            seed,
        )


def run_simulations_tfinal(
    sim_folder,
    model_class,
    params,
    t_final_vec,
    n_sims,
    return_matrices=True,
    compute_stats=True,
    initial_seed=42,
    sweep_n=10,
):
    """
    Run repeated independent t_final sweeps at fixed coupling and store them in a dated batch folder.
    """
    params_local = copy.deepcopy(params)
    model_name = _get_model_name(model_class, params_local)
    model_dir = os.path.join(os.fspath(sim_folder), model_name)
    an.create_folder(model_dir)

    existing_batches = [
        d
        for d in an.identify_files(model_dir, keywords=[model_name])
        if os.path.isdir(os.path.join(model_dir, d))
    ]
    sim_id = len(existing_batches)
    sim_id_str = an.fill_index(sim_id)
    today = an.get_date()
    sim_folder_specific = os.path.join(
        model_dir, f"{sim_id_str}_{model_name}_{today}_tfinalSweep"
    )
    an.create_folder(sim_folder_specific)

    for sweep_index in range(sweep_n):
        seed = int(initial_seed) + sweep_index
        params_local["seed"] = seed
        clear_output(wait=True)
        print(
            f"Running model {model_name} - sweep {sweep_index + 1} of {sweep_n} (t_final)"
        )
        run_single_sweep_tfinal(
            model_class,
            params_local,
            t_final_vec,
            n_sims,
            return_matrices,
            compute_stats,
            sim_folder_specific,
            sweep_index,
            seed,
        )


# IV) -- Load simulation data --

def load_data(sim_folder, model_name, sim_id):
    """
    Load all HDF5 sweep files from a saved simulation batch directory on disk.
    """
    simuls_path = os.path.join(os.fspath(sim_folder), str(model_name).lower())
    if not os.path.exists(simuls_path):
        raise FileNotFoundError(f"Model simulation directory not found: {simuls_path}")

    paths = [
        d
        for d in an.identify_files(simuls_path, exclude=[".tmp", ".DS_Store"])
        if os.path.isdir(os.path.join(simuls_path, d))
    ]
    if not paths:
        raise FileNotFoundError(f"No simulation batches found in: {simuls_path}")

    sim_path = os.path.join(simuls_path, paths[sim_id])
    sim_files = [
        f
        for f in an.identify_files(sim_path, exclude=[".tmp", ".DS_Store"])
        if f.lower().endswith((".hdf5", ".h5"))
    ]

    data = []
    for data_file in sim_files:
        full_file_path = os.path.join(sim_path, data_file)
        d = an.load_hdf5_json_v2(full_file_path)
        if isinstance(d, dict) and "params" in d:
            d["params"] = an.normalize_params_payload(d.get("params"))
        data.append(d)

    return data


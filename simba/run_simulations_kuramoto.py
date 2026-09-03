import numpy as np
import copy
import os
import json
from .dynamics import *
from . import analysis as an
from IPython.display import clear_output


# I) -- Global simulation sweeps --

def sweep_coupling(model_class, params, coupling_vec, n_sims, return_matrices=False, compute_stats=True):
    """
    Run a coupling sweep for a given activity model.
    """

    params_local = copy.deepcopy(params)
    params_local["coupling"] = coupling_vec[0]
    sim = model_class(params_local)

    FCs_out_stack = []
    stats_out_stack = []
    x0s_stack = []

    for coupling in an.progress_bar(coupling_vec):
        sim.coupling = coupling
        if compute_stats:
            FCs_out, stats_out = sim.generate_FC(n_sims, return_matrices=return_matrices, compute_stats=True, show_progress=True)
            stats_out_stack.append(stats_out)
        else:
            FCs_out = sim.generate_FC(n_sims, return_matrices=return_matrices, compute_stats=False, show_progress=True)

        FCs_out_stack.append(FCs_out)
        
        if hasattr(sim, 'saved_x0s') and sim.saved_x0s is not None:
            x0s_stack.append(sim.saved_x0s)

    results = {
        "model": sim.name,
        "params": params_local,
        "coupling": coupling_vec,
        "fc": np.asarray(FCs_out_stack),
        "stats": stats_out_stack,
        "seed": params["seed"],
        "omegas": sim.saved_omegas if hasattr(sim, 'saved_omegas') else None,
        "x0s": np.asarray(x0s_stack) if len(x0s_stack) > 0 else None,
    }

    return results 

def sweep_tfinal(model_class, params, t_final_vec, n_sims, return_matrices=False, compute_stats=True):
    """
    Run a t_final sweep for a fixed coupling value.
    """
    params_local = copy.deepcopy(params)
    params_local["t_final"] = t_final_vec[0]
    sim = model_class(params_local)

    FCs_out_stack = []
    stats_out_stack = []

    for tfin in an.progress_bar(t_final_vec):
        sim.t_final = tfin
        if compute_stats:
            FCs_out, stats_out = sim.generate_FC(n_sims, return_matrices=return_matrices, compute_stats=True, show_progress=True)
            stats_out_stack.append(stats_out)
        else:
            FCs_out = sim.generate_FC(n_sims, return_matrices=return_matrices, compute_stats=False, show_progress=True)

        FCs_out_stack.append(FCs_out)

    results = {
        "model": sim.name,
        "params": params_local,
        "t_final": t_final_vec,
        "fc": np.asarray(FCs_out_stack),
        "stats": stats_out_stack,
        "seed": params["seed"],
    }
    return results


# II) -- Run and store a single sweep --

def run_single_sweep_coupling(model_class, base_params, coupling_vec, n_sims, return_matrices, compute_stats, sim_folder_specific, sweep_index, seed):
    """
    Run and save one coupling sweep.
    """

    params = copy.deepcopy(base_params)
    params["seed"] = seed

    results = sweep_coupling(model_class, params, coupling_vec, n_sims, return_matrices, compute_stats)

    instance_temp = model_class(params)
    model_name = instance_temp.name.lower()

    sim_iteration_str = an.fill_index(sweep_index)
    file_name = f"{sim_iteration_str}_{model_name}_seed={seed}.hdf5"
    full_path = sim_folder_specific + file_name

    an.save_hdf5_or_json_atomic(full_path, results)
    print("Saved", file_name)


def run_single_sweep_tfinal(model_class, base_params, t_final_vec, n_sims, return_matrices, compute_stats, sim_folder_specific, sweep_index, seed):
    """
    Run and save one t_final sweep.
    """
    params = copy.deepcopy(base_params)
    params["seed"] = seed

    results = sweep_tfinal(model_class, params, t_final_vec, n_sims, return_matrices, compute_stats)

    instance_temp = model_class(params)
    model_name = instance_temp.name.lower()

    sim_iteration_str = an.fill_index(sweep_index)
    file_name = f"{sim_iteration_str}_{model_name}_tfinal_seed={seed}.hdf5"
    full_path = sim_folder_specific + file_name

    an.save_hdf5_or_json_atomic(full_path, results)
    print("Saved", file_name)


def run_single_sweep_coupling_npz(*args, **kwargs):
    """
    DEPRECATED: Use `run_single_sweep_coupling_hdf5_compact` instead.
    This function has been disabled to enforce HDF5 storage.
    """
    raise NotImplementedError(
        "run_single_sweep_coupling_npz is deprecated. "
        "Please use run_single_sweep_coupling_hdf5_compact (and .h5/.hdf5 extension) instead."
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
    """Run a coupling sweep and save a compact HDF5 cache (recommended).

    This is the HDF5 equivalent of `run_single_sweep_coupling_npz`, intended for
    analysis pipelines that want fast caching (e.g., Figure 4b) but prefer HDF5.

    Saved fields (datasets/attrs):
      - coupling (dataset)
      - fc_mean (dataset)
      - seed (attr)
      - model (attr)
      - params_json (attr)
    """

    out_path = str(out_path)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    def _resolve_existing_cache_path(p: str) -> str:
        if os.path.exists(p):
            return p
        root, ext = os.path.splitext(p)
        if ext == "":
            for e in (".hdf5", ".h5", ".npz", ".npy"):
                cand = root + e
                if os.path.exists(cand):
                    return cand
            return p
        for e in (".hdf5", ".h5", ".npz", ".npy"):
            cand = root + e
            if os.path.exists(cand):
                return cand
        return p

    resolved_path = _resolve_existing_cache_path(out_path)

    if os.path.exists(resolved_path) and (not overwrite):
        dat = an.load_hdf5_or_legacy(resolved_path, preferred_exts=(".hdf5", ".h5", ".npz", ".npy"), allow_pickle=True)
        if isinstance(dat, np.ndarray):
            seed_val = None
            if seed is not None:
                seed_val = int(seed)
            elif isinstance(base_params, dict) and base_params.get("seed", None) is not None:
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
            "seed": int(dat.get("seed", -1)) if dat.get("seed", None) is not None else None,
            "model": str(dat.get("model")) if dat.get("model", None) is not None else None,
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

    fc_out = np.asarray(results["fc"])
    if fc_out.ndim == 4:
        fc_mean = np.mean(fc_out, axis=1)
    elif fc_out.ndim == 3:
        fc_mean = fc_out
    else:
        raise ValueError(f"Unexpected fc array shape: {fc_out.shape}")

    instance_temp = model_class(params)
    model_name = instance_temp.name.lower() if hasattr(instance_temp, "name") else str(model_class)

    try:
        params_json = json.dumps(an.normalize_params_payload(params))
    except Exception:
        try:
            params_json = json.dumps(params, default=str)
        except Exception:
            params_json = str(params)

    # Default extension: .hdf5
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


# III) -- Automation of simulation sweeps --

def run_simulations_coupling(sim_folder, model_class, params, coupling_vec, n_sims, return_matrices=True, compute_stats=True, initial_seed=42, sweep_n=10):
    """
    Run repeated coupling sweeps and store them in the target folder.
    """

    instance_bidon = model_class(params)
    model_name = instance_bidon.name.lower()
    an.create_folder(sim_folder + model_name)

    sim_id = len(an.identify_files(sim_folder + model_name, keywords=[model_name]))
    sim_id_str = an.fill_index(sim_id)
    today = an.get_date()
    sim_folder_specific = sim_folder + model_name + f"/{sim_id_str}_{model_name}_{today}/"
    an.create_folder(sim_folder_specific)

    for sweep_index in range(sweep_n):
        seed = initial_seed + sweep_index
        params["seed"] = seed
        clear_output(wait=True)
        print("Running model", model_name, "- sweep", sweep_index + 1, "of", sweep_n, "(coupling)")
        run_single_sweep_coupling(model_class, params, coupling_vec, n_sims, return_matrices, compute_stats, sim_folder_specific, sweep_index, seed)

def run_simulations_tfinal(sim_folder, model_class, params, t_final_vec, n_sims, return_matrices=True, compute_stats=True, initial_seed=42, sweep_n=10):
    """
    Run repeated t_final sweeps at fixed coupling.
    """
    instance_bidon = model_class(params)
    model_name = instance_bidon.name.lower()
    an.create_folder(sim_folder + model_name)

    sim_id = len(an.identify_files(sim_folder + model_name, keywords=[model_name]))
    sim_id_str = an.fill_index(sim_id)
    today = an.get_date()
    sim_folder_specific = sim_folder + model_name + f"/{sim_id_str}_{model_name}_{today}_tfinalSweep/"
    an.create_folder(sim_folder_specific)

    for sweep_index in range(sweep_n):
        seed = initial_seed + sweep_index
        params["seed"] = seed
        clear_output(wait=True)
        print("Running model", model_name, "- sweep", sweep_index + 1, "of", sweep_n, "(t_final)")
        run_single_sweep_tfinal(model_class, params, t_final_vec, n_sims, return_matrices, compute_stats, sim_folder_specific, sweep_index, seed)

# IV) -- Load simulation data --

def load_data(sim_folder, model_name, sim_id):
    """
    Load one saved simulation batch from disk.
    """

    simuls_path = sim_folder + model_name.lower() + "/"
    paths = an.identify_files(simuls_path)
    paths = sorted(paths)
    sim_path = simuls_path + paths[sim_id] + "/"
    sim_files = an.identify_files(sim_path)
    sim_files = sorted(sim_files)

    data = []

    for data_file in sim_files:
        d = an.load_hdf5_json_v2(sim_path + data_file)
        if isinstance(d, dict) and "params" in d:
            d["params"] = an.normalize_params_payload(d.get("params"))
        data.append(d)

    return data


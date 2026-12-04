# SIMBA
**Structure Influence on Models of Brain Activity**

---

SIMBA is an open-source Python library for the numerical simulation and analysis of dynamical processes on complex networks, with particular applications to network neuroscience and structure–function relationships. It provides tools for simulating coupled oscillator systems and investigating how connectivity shapes emergent collective dynamics.

SIMBA currently focuses on the Kuramoto model and related phase-oscillator systems, with support for additional dynamical models planned in future releases.

<div align="center">
 <img src="simba/logo_SIMBA_v1.png" alt="SIMBA Logo" width="300"/>
</div>



## Project structure

### `simba/` package
This directory contains the source code for the SIMBA library.

| File | Description |
| :--- | :--- |
| **`dynamics.py`** | Defines the `Model` base class and specific neural mass models. Implements numerical integrators (Runge-Kutta 4, Euler-Maruyama, adaptive RK45) and core dynamical equations. |
| **`analysis.py`** | Provides tools for statistical analysis, synchronization measures (order parameters), and data management (HDF5, Pickle and Numpy I/O). |
| **`functions_FC.py`** | Contains utility functions for computing FC matrices using various metrics (Pearson correlation, covariance, cosine similarity, phase locking value, etc.). |
| **`run_simulations_kuramoto.py`** | Specific routines for running simulations of the Kuramoto model. |

### `notebooks/` directory
This directory contains the specific code used to reproduce the numerical results reported in *Analytical prediction of correlations from connectivity in phase-oscillator networks* (A. P. Légaré et al., 2026), available on arXiv: https://doi.org/10.48550/arXiv.2612.02251. The examples demonstrate the use of SIMBA for simulating networks of Kuramoto oscillators and for analyzing structure–correlation relationships in empirical and synthetic networks.

| File | Description |
| :--- | :--- |
| **`utils/`** | Utility functions for centralizing analytical results, as well as data processing and visualization tools in the notebooks. |
| **`Fig1b_prefactors_validation.ipynb`** | Validation of the analytically predicted global prefactors in the Kuramoto model. |
| **`Fig2ab_accuracy_of_FC_prediction.ipynb`** | Analysis of the accuracy of the FC prediction from SC using the Kuramoto model on the zebrafish connectome. |
| **`Fig3a_SCFC_relationships.ipynb`** | Analysis of the relationships (theoretical and simulated) between SC and FC in the Kuramoto model on the zebrafish connectome. |
| **`Fig3b_gamma_lambda_heatmaps.ipynb`** | Visualization of the gamma-lambda heatmap for reconstruction error in the Kuramoto model on the zebrafish connectome. |
| **`Fig4_all_networks.ipynb`** | Benchmarking the reconstruction error across many synthetic and empirical networks in the Kuramoto model. |
| **`FigS_[...].ipynb`** | Supplementary figures for the manuscript.|

## About

SIMBA is being developed as part of **Arthur P. Légaré's M.Sc. research project in Physics** at Université Laval, building on work initiated in 2023. The project is supervised by [Patrick Desrosiers](https://github.com/pdesrosiers) ([Dynamica Lab](https://github.com/DynamicaLab)), co-supervised by **Nicolas Doyon**, and conducted in collaboration with **Antoine Légaré**.

## Funding

A.P.L. acknowledges financial support from:

- **Fonds de recherche du Québec (FRQ)** (DOI: 10.69777/2010560);
- **UNIQUE Centre** (Excellence Scholarship);
- **Département de physique, de génie physique et d'optique, Université Laval** (Excellence Scholarship);
- **Centre interdisciplinaire en modélisation mathématique de l'Université Laval (CIMMUL)** (Interdisciplinary Scholarship).

## Affiliations

- **Arthur P. Légaré** — Département de physique, de génie physique et d'optique, Université Laval, Québec, Canada; CIMMUL, Dynamica Lab.
- **Antoine Légaré** — Département de biochimie, de microbiologie et de bio-informatique, Université Laval, Québec, Canada; CERVO Brain Research Centre, Dynamica Lab.
- **Nicolas Doyon** — Département de mathématiques et de statistique, Université Laval, Québec, Canada; CERVO Brain Research Centre; CIMMUL.
- **Patrick Desrosiers** — Département de physique, de génie physique et d'optique, Université Laval, Québec, Canada; CERVO Brain Research Centre; CIMMUL; Dynamica Lab.

## Acknowledgements

The authors thank **Benjamin Claveau** and **Vincent Thibeault** for helpful discussions, and **Félix Dubé** for his contributions to the development of this project.

## Competing interests

The authors declare no competing interests.

***

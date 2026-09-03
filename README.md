# SIMBA
**Structure Influence on Models of Brain Activity**

---

SIMBA is a Python library designed for the numerical simulation of brain activity models and the analysis of the relationship between structural connectivity (SC) and functional connectivity (FC).
SIMBA currently focuses on the Kuramoto model, but will eventually support other models.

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
This directory contains the specific code used for the manuscript *Analytical structure-function mapping from direct and indirect pathways in phase oscillator networks* by A. Légaré, N. Doyon & P. Desrosiers (2026). These notebooks show the usage of SIMBA for simulating the Kuramoto model and analyzing the relationship between structural and functional connectivity.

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

SIMBA is developed as part of **Arthur Légaré's M.Sc. research project in Physics** at Université Laval, under the supervision of [Patrick Desrosiers](https://github.com/pdesrosiers) ([Dynamica Lab](https://github.com/DynamicaLab)) and the co-supervision of **Nicolas Doyon**.

## Funding

A.L. acknowledges financial support from:

- **Fonds de recherche du Québec (FRQ)** (DOI: 10.69777/2010560);
- **UNIQUE Centre** (Excellence Scholarship);
- **Département de physique, de génie physique et d'optique, Université Laval** (Excellence Scholarship);
- **Centre interdisciplinaire en modélisation mathématique de l'Université Laval (CIMMUL)** (Interdisciplinary Scholarship).

## Affiliations

- **Arthur Légaré** — Département de physique, de génie physique et d'optique, Université Laval, Québec, Canada; CIMMUL.
- **Nicolas Doyon** — Département de mathématiques et de statistique, Université Laval, Québec, Canada; CERVO Brain Research Centre; CIMMUL.
- **Patrick Desrosiers** — Département de physique, de génie physique et d'optique, Université Laval, Québec, Canada; CERVO Brain Research Centre; CIMMUL; Dynamica Lab.

## Acknowledgements

The authors thank **Antoine Légaré** and **Benjamin Claveau** for helpful discussions, and **Félix Dubé** for his contributions to the development of this project.

## Competing interests

The authors declare no competing interests.

***

<!--
PREVIOUS VERSION
## Funding and affiliations
A.L. acknowledges financial support from the Fonds de recherche du Québec (DOI : 10.69777/2010560), the UNIQUE Centre (excellency scolarship), Département de physique, génie physique et optique de l'Université Laval (excellency scolarship), and CIMMUL (interdisplinary scolarship). The authors are affiliated with the Département de physique, de génie physique et d'optique at Université Laval, Québec, Canada (A.L. and P.D.), the Département de mathématiques et de statistique at Université Laval, Québec, Canada (N.D.), and the Centre de recherche CERVO at Université Laval, Québec, Canada (N.D. and P.D.). All three authors are members of the Centre interdisciplinaire en modélisation mathématique de l'Université Laval (CIMMUL). The authors declare no competing interests.
-->
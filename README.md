# Observation error and discreteness confound inference of Allee effects in stochastic tumor population models

The MATLAB code fits a family of stochastic differential equation (SDE) models with Allee-type drifts,

$$dX_t = b(X_t)\,dt + \tau X_t^{\gamma}\,dW_t,\qquad \tfrac12\le\gamma\le1,$$

to time-lapse counts of BT-474 breast cancer cells seeded at one to eighteen cells per well. It then tests whether the low-density labels returned by the fits are properties of the cells or of how the cells are counted:

- model-free diagnostics of counting error and calibration of a counting-error model ($O_{\mathrm{cal}}$);
- a simulation study under the exact experimental design;
- low-count cutoff and zero-policy analyses;
- a goodness-of-fit check by the randomized probability integral transform.

## Repository structure

```text
.
├── code/
│   ├── models/        drift and diffusion functions and the registry of the 10 models (Table 1)
│   ├── likelihood/    transition likelihoods (Euler, Ozaki, log-domain, Ait-Sahalia order 2),
│   │                  grouped-moment likelihood, multistart fitting, AICc/BIC, profiles
│   ├── simulation/    Euler-Maruyama, Milstein and Ozaki simulators, boundary treatment at zero
│   ├── analysis/      moment equations and closure, grouped moments, whole-well bootstrap,
│   │                  boundary classification, existence/uniqueness checks
│   ├── data_utils/    loading and cleaning of the BT-474 data
│   ├── main/          driver scripts (run_*.m) that reproduce the analyses of the paper
│   └── tests/         unit tests for the model registry, simulators and likelihoods
└── data/
    ├── raw/           BT474_dataset.mat (410 well records) and an extraction script
    └── processed/     bt474_clean.csv / .mat: the 357 retained wells on the 4-h grid
```

Running a driver creates `outputs/`, `figures/` and `docs/` at the top level; these folders are not tracked by git.

## Requirements

- MATLAB R2020b or later.
- Optimization Toolbox (`fmincon`; `fminsearch` is used as a fallback).
- Symbolic Math Toolbox, used once by `negLogLikAitSahalia.m` to generate the derivatives of the transformed drift.
- Parallel Computing Toolbox (optional). The simulation study and the localization tests run replicates in `parfor` when a pool is available.

No other toolboxes are needed. Several drivers also run in GNU Octave, with slower fits.

## Data

`data/raw/BT474_dataset.mat` contains the BT-474 low-density growth data of Johnson et al. (2019), *Cancer cell population growth kinetics at low densities deviate from the exponential growth model and suggest an Allee effect*, PLoS Biology 17(8): e3000399. Please cite that article when using the data.

`code/main/run_data_explore.m` builds `data/processed/bt474_clean.*` from the raw file. It keeps every record with a valid positive integer initial count and no quality-control flag: 357 wells, N0 = 1–18, 30,913 counts. The processed files are included, so this step is optional.

## Quick start

Open MATLAB in the repository folder and run, for example:

```matlab
addpath(genpath('code'))
run('code/tests/testModelRegistry.m')        % quick check of the model registry
run('code/tests/testSimulationGBM.m')        % check of the SDE simulators against exact GBM
```

Each driver adds the folders it needs to the path and writes its results to `outputs/` (CSV and MAT files) and `figures/`.

## Reproducing the analyses

Run the drivers in `code/main/` in this order; later steps read the outputs of earlier ones.

| Step | Driver | What it does | Paper |
|---|---|---|---|
| 1 | `run_data_explore` | Cleans the raw data and writes `data/processed/` (optional, files included) | Sec. 3.1, Table 2 |
| 2 | `run_layer1_environmental` → `run_layer2_demographic` → `run_layer3_gamma` | Fits all 10 models to the 357 wells (analysis A) with γ = 1, γ = ½ and γ free | Sec. 3.2, 4.1 |
| 3 | `run_fullgrid_sensitivity` → `run_johnson_subset_transition` → `run_johnson_style_moments` | Full-grid fits; the 114-well subset with the transition likelihood (B) and with the grouped-moment likelihood (C) | Sec. 3.2–3.3, 4.1 |
| 4 | `run_artifact_T0` | Model-free counting-error diagnostics and calibration of the counting-error model O_cal | Sec. 3.5, 4.2 |
| 5 | `run_artifact_T1` | Simulation study on the exact design (stages: `dryrun`, `timing`, `pilot`, `full`, `secondary`, `summarize`, `cutoffA3`) | Sec. 3.6, 4.3–4.5, 4.8 |
| 6 | `run_artifact_T2T3` | Low-count cutoff and zero-policy refits of the real data (stages: `dryrun`, `run`, `summarize`) | Sec. 3.7, 4.5–4.6 |
| 7 | `run_T9_pit` | Randomized PIT goodness of fit (reads the fits of step 6) | Sec. 3.8, 4.7 |

Stages are selected through an options structure, for example:

```matlab
run_artifact_T1(struct('stage','pilot'))
run_artifact_T1(struct('stage','full'))
run_artifact_T1(struct('stage','summarize'))
run_artifact_T2T3(struct('stage','run'))
```

Supporting drivers:

- `run_math_analysis`: numerical checks of the boundary and nesting results (Sec. 2).
- `run_simulators`: verification of the SDE simulators.
- `run_uncertainty` and `run_model_data_method_sensitivity`: uncertainty and sensitivity analyses.

### Run time and resuming

The real-data fits (steps 2–3, 6) take minutes to hours on a desktop computer. The full simulation study (step 5) fits several thousand data sets and takes many hours; a parallel pool is recommended. `run_artifact_T1` and `run_artifact_T2T3` save one file per replicate or fit and skip work that is already on disk, so an interrupted run can be restarted with the same command.

### Reproducibility

All random numbers are generated from fixed seeds that are set inside each driver. Every prespecified choice and amendment of the simulation protocol is listed with its date in Supplementary Material S2 of the article.

## Main functions

| Function | Purpose |
|---|---|
| `getModelRegistry` | The 10 drift structures (exponential or logistic backbone × none, strong, weak, signed strong–weak, hyper Allee factor), bounds and starting values |
| `negLogLikAitSahalia` | Order-2 closed-form transition density of Aït-Sahalia (2002) after the Lamperti transform, with trimming and validity guards |
| `negLogLikGroupedMoments` | Gaussian composite likelihood of grouped means and variances (second-order moment closure) |
| `fitOneModel`, `fitAllModels` | Bounded multistart maximum-likelihood fitting and model comparison by AICc |
| `simulateSDE` | Simulation of the SDE models with an absorbing zero |

See `code/likelihood/README.md` for details of the likelihood code.

## Citation

If you use this code, please cite the article above (citation details will be added on publication) and, for the data, Johnson et al. (2019).

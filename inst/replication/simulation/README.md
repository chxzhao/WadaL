# Monte Carlo experiments

This module reproduces Section 3 and Appendix G.1 of the paper. The immutable inputs in `published/` are counts and summaries from synthetic experiments. The fitted-portfolio experiments in Appendix G.3 belong to the empirical replication.

## Signal energy

`WadaL::wadal_signal_energy(model = c(1, 3), N = 200, support = c(1, 200))` gives the four endpoints in Section 3 using the population covariance and the inclusion probabilities of a uniformly sampled support. Specify `support = 1:200` for the complete curves. Through either the R or Python driver, `published`, `collect` and the complete `full` run also write `signal_energy.csv`.

## Run from R

After installing the package, choose a writable output directory and a Python environment containing the dependencies in `requirements.txt`. Source checkout users can also source `reproduce.R` from this directory.

```r
WadaL::reproduce_simulation("results/reported", mode = "published")
WadaL::reproduce_simulation("results/smoke", mode = "smoke")
WadaL::reproduce_simulation("results/full", mode = "full", workers = 8L)
```

For a local checkout, the equivalent direct commands from this directory are

```sh
python3 -m pip install -r requirements.txt
python3 reproduce.py published --output results/reported
python3 reproduce.py smoke --output results/smoke
python3 reproduce.py full --workers 8 --output results/full
```

- **published** checks the four archived aggregate files and recomputes all table cells and figure points. Read `checks/paper_comparison.json` for file-level comparisons with the released chapter. PDF metadata and font files can differ across plotting installations. This path uses the original production estimates and finishes in seconds.
- **smoke** generates three actual production panels from their seed streams. It fits each test with all 199 bootstraps and compares all seven native probabilities with archived checkpoints. The fixtures include a size-only reference, a power evaluation (supports 0, 1, 5, 20 and 200), and a skewed high-dimensional design. The comparison uses a numerical tolerance for platform variation.
- **full** generates the complete experiment from seeds and aggregates it. Each configuration has independent reference and evaluation samples. Checkpoints are written atomically under `batches/`; rerunning the same command resumes. The original production run used an HPC cluster. Each of 111,904 panel realizations requires 199 bootstrap draws; plan resources accordingly. Linux with a C++ compiler and LP64 BLAS/LAPACK, or macOS with the Xcode command line tools, supports the QUIC refits. Python 3.9 or later is required.
- For distributed execution, e.g. one configuration per Slurm array element, run `python3 reproduce.py full --config M1_normal_N100_T100 --output results/full` (one of the 96 IDs) on assigned workers. Run `python3 reproduce.py collect --output results/full` after all configurations finish. The full-scope Holm correction uses all 19,200 comparisons per reporting mode. Keep packages and numerical libraries consistent across workers. `WADAL_QUIC_CACHE` can override the default writable build cache under the output folder.

## Scientific protocol

`engine/design.py` defines factors, innovations, covariance structures, nested random supports and seeds. Each setting is indexed by model, innovation law, T and N, in this order. Master seed 20261120 and `SeedSequence([20261120, config_index, role_key, replication])` select independent NumPy PCG64 streams. Reference/evaluation role keys are 101/211. Appending 991 and extracting an unsigned 64-bit child seed starts the bootstrap. `N=200,T=100` uses 1,000 evaluation and 999 reference panels; each other design uses 500 and 499, respectively. Nonzero alternatives occur only in the 16 power configurations. Signal supports vary from 1 through 200 at fixed `T ||alpha||^2 = 10 log N`.

`engine/simulation_core.py` computes PY, MAX, COM, MAX2, max-k, adaL and WadaL in this order. Rademacher signs are common across assets and candidate orders; the regressions, residual variances and WadaL graphical lasso are refitted in each draw. The all-order probability includes ties and the add-one correction. The clipping level is the larger of 1/(N+T) and 1/(B+2). The screened max-k method uses independent Gaussian multipliers generated after the sign bank. Native 5% decisions use strict p < 0.05. Adjusted power compares an observed score with an independent model-specific synthetic null sample and conditions on that sample. Even and odd reference subsamples give the split-bank diagnostics. The two clipping variants share the generated panels. The full collector compares both sets of rates, paired results and cutoffs, and records the results in `clipping_sensitivity.json`. The published path compares the archived aggregate hashes, which are also listed in `published/provenance.json`.

## Paper-to-file index

Tables appear under `tables/`; figure PDFs under `figures/`, and their full curves under `figures/data/`. The file stems retain the identifiers of the standalone simulation chapter. For example, its figure A1 is figure S1 in the integrated paper.

| Integrated paper | Files | Calculation |
| --- | --- | --- |
| Tables 1–3 | table_size_n100, table_size_n200, table_size_n400 | Native size of seven tests by N; four accompanying table_size_model CSVs contain all original cells |
| Figures 1–4 | figure_1_model1_adjusted through figure_4_model4_adjusted | Independent-null adjusted power for every support size and law |
| Tables S1–S4 | table_A1_size_model1 through table_A4_size_model4 | Native and adjusted size for the 96 settings |
| Table S5 | table_A5_size_ranges | Minimum, unweighted mean and maximum size |
| Table S6 | table_A6_native_power_bands | Native power by support range |
| Table S7 | table_A7_power_by_law | Power by model and innovation law |
| Table S8 | table_A8_model_paired | Paired gains and Holm comparisons by model |
| Table S9 | table_A9_reference_sensitivity | Power differences for full, even and odd null reference banks |
| Table S10 | table_A10_local_bank_sensitivity | Pointwise sensitivity to the split reference samples |
| Table S11 | table_3_paired | Paired gains and Holm comparisons across models |
| Table S12 | table_2_power_bands | Adjusted power by support range |
| Figures S1–S4 | figure_A1_model1_native through figure_A4_model4_native | Native power curves |
| Section 3 and S1.2 text | paper_numbers.json, table CSVs, figure point CSVs, clipping_sensitivity.json | Mean rejection frequencies, direction-dependent signal energy and support-specific power comparisons |

QUIC 1.2 copyright and GPLv3 license accompany its source in `engine/engine_quic/`. Build artifacts are generated locally. The R package API computes the proposed test on user-supplied data; the original seven-method simulation uses the published NumPy RNG streams.

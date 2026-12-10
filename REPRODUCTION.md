# Replication guide for the second version of the paper

All adaptive component tests in both chapters use inclusive add-one empirical upper tails from a common bank of completely refitted datewise wild bootstrap draws. The simulated tests use 199 draws. The primary portfolio tests use 999. The second-stage, independent-null size adjustment in Section 3 serves the Monte Carlo power comparisons. The market tests apply the combination directly.

Install the R package from the root of this repository with `R CMD INSTALL .`. For the reproduction drivers, create a separate Python 3.10 environment and install the scientific dependencies in `requirements-python.txt`. Set `WADAL_PYTHON` to that environment's Python executable before calling R. A C++ compiler, BLAS and LAPACK are needed to build the graphical-lasso code. The simulation reference run used NumPy 1.23.5, SciPy 1.10.0, threadpoolctl 3.1.0 and one BLAS thread per worker. Record the software versions, compiler and BLAS when comparing fresh simulation runs.

## Manuscript exhibits

| Integrated manuscript | Quantity | Driver |
|---|---|---|
| Tables 1–3 | Native sizes at N = 100, 200 and 400 | Simulation |
| Section 3, population signal energy | Model 1 and 3 expectations over equal-amplitude supports | `wadal_signal_energy()`; the R simulation driver also writes `signal_energy.csv` |
| Figures 1–4 | Size-adjusted power for covariance models 1–4 | Simulation |
| Tables S1–S5 | Native and independently adjusted sizes by design, with the ranges across designs | Simulation |
| Tables S6–S8 | Native power by support range, innovation law and paired comparisons by model | Simulation |
| Tables S9–S12 | Null-bank sensitivity, multiplicity-adjusted paired comparisons and size-adjusted power by support range | Simulation |
| Figures S1–S4 | Native power curves for covariance models 1–4 | Simulation |
| Table 4 | Characteristic alpha spreads and joint rejection rates | Rolling market application |
| Table 5 | Median FF5 spread alpha and paired order-specific probabilities in discordant windows | Empirical, `comparisons` |
| Figures 5–6 | Cross-sectional alpha medians and change in empirical component probabilities | Rolling market application |
| Tables S13–S14 | Year-end comparisons across six panels and order-by-order decisions | Rolling market application |
| Figure S5 | Rolling FF5 combined probabilities | Rolling market application |
| Tables S15–S16 | Residual and loading diagnostics, bootstrap and whitening sensitivities | Rolling market application |
| Table S17, Figure S6 | Fitted-market null sizes and equal-signal-strength power | Empirical fitted experiments |
| Table S18 | FF5 component, adaptive and GRS rejection counts in 217 windows per sort | Empirical, `comparisons` |
| Appendix, rolling solver accuracy | Recheck observed and refitted KKT residuals and the resulting component and combined probabilities | Empirical, `solver` |

## Running the workflows

```r
library(WadaL)
# Build new results in writable directories outside the checkout.
reproduce_simulation("~/wadal-work/sim-published", "published")
reproduce_simulation("~/wadal-work/sim-smoke", "smoke")
reproduce_empirical("~/wadal-work/emp-smoke", "smoke")

# Reproduce one published monthly window after acquiring the French files:
# reproduce_empirical("~/wadal-work/market", "prepare", raw_dir = "~/french-data")
# reproduce_empirical("~/wadal-work/market", "market",
#                     case = "SizeInv100_EW_FF5_T180_200712")

# After the prepare stage, generate the two new tables without the fitted simulations:
# reproduce_empirical("~/wadal-work/market", "comparisons", workers = 4)
# reproduce_empirical("~/wadal-work/market", "solver", workers = 4)
wadal_signal_energy()

# Full production budgets. These calls can take substantial cluster time.
# reproduce_simulation("~/wadal-work/sim-full", "full", workers = 8)
# reproduce_empirical("~/wadal-work/market", "all",
#                     raw_dir = "~/french-data", workers = 8)
```

The published-summary route rebuilds simulation exhibits from saved simulation summaries. The full route generates data, fits tests and builds the simulation summaries from the seeds. Compute costs are especially high for the power curves, the rolling bootstrap banks and the fitted portfolio experiments. Follow the module-specific guides below for staged runs and checks.

- [Monte Carlo programs](inst/replication/simulation/)
- [Market application, data sources and fitted designs](inst/replication/empirical/)
- [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)

The empirical chapter uses the September 2026 release and restricts returns to January 1993–December 2025. Download the specified French files to an external directory. Data-library revisions can change earlier months. Keep the source release and checksum information together with the results; overlapping rolling windows describe historical rejection frequencies.

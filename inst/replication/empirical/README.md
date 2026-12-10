# Empirical application and fitted portfolio designs

Use the package function `WadaL::reproduce_empirical()` or call the stage runner directly. The source package contains no portfolio returns, factors, fitted datasets, saved p-values, bootstrap banks, figures or paper result tables. All generated files go to a separate writable directory.

Install the shared Python requirements from the repository root and a C++ compiler and LP64 BLAS/LAPACK. macOS builds with Accelerate. Configure one BLAS thread per worker. The original empirical numerical routines use NumPy, SciPy, a compiled QUIC solver and Matplotlib. The R package's public test can also be called directly on a new return/factor panel. Published seeds use the NumPy random stream.

From this directory:

```sh
python3 run.py smoke --output-dir /tmp/wadal-smoke
python3 run.py prepare --output-dir ~/wadal-results --raw-dir ~/French-zips
python3 run.py market --output-dir ~/wadal-results --case SizeInv100_EW_FF5_T180_202512
python3 run.py comparisons --output-dir ~/wadal-results --workers 4
python3 run.py solver --output-dir ~/wadal-results --workers 4
python3 run.py market --output-dir ~/wadal-results --workers 4
python3 run.py fitted --output-dir ~/wadal-results --workers 4
python3 run.py diagnostics --output-dir ~/wadal-results --workers 4
python3 run.py tables --output-dir ~/wadal-results
```

Alternatively, `all` runs the stages in order; `prepare` and `all` fetch the archives if `--raw-dir` is omitted. The smoke test is synthetic. Market and fitted computations checkpoint each completed window/design. Keep the working directory, rerun the same command after an interruption and use a different directory for a new vintage or implementation. The optional CLI flag `--case` runs one chosen market window or fitted dataset at its full original budget and saves its individual JSON. The complete diagnostics stage uses the market records. Workers distribute independent cases.

## Data

[Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). All nine direct HTTPS archive links, original archive SHA-256 and selected array hashes are in [design/sources.json](design/sources.json). For manual retrieval save the ZIPs under the filenames at these links:

| Input |  Monthly data |
|---|---|
| Standard factor models | [Three factors](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip), [five factors](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip) |
| 100 portfolios by investment or profitability | [Size–investment](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/100_Portfolios_ME_INV_10x10_CSV.zip), [size–operating profitability](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/100_Portfolios_ME_OP_10x10_CSV.zip), each both equal- and value-weighted |
| Industry benchmark | [49 industries](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_CSV.zip), value-weighted |
| Composite 100 (four 25-portfolio sorts) | [Book-to-market](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/25_Portfolios_5x5_CSV.zip), [profitability](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/25_Portfolios_ME_OP_5x5_CSV.zip), [investment](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/25_Portfolios_ME_INV_5x5_CSV.zip), [prior return](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/25_Portfolios_ME_Prior_12_2_CSV.zip), value-weighted |

The original files were retrieved in November 2026. The primary common sample is January 1993–December 2025. The annual extensions retain the longer available histories. The parser selects the monthly block, converts percentages to decimals exactly once and subtracts the RF series from the corresponding factor model. Factors and returns are aligned by month. The provider updates its archives. The default validates the selected analysis arrays so that a later archive adding only new months is accepted. If a historical return is revised, obtain the matching vintage, or explicitly use `--allow-revised-data` in a new directory to study the revised series. Original numerical verification should use the paper vintage.

## Empirical exhibits

| Paper result | Object under the working directory | Generating calculation |
|---|---|---|
| Table 4 | `tables/primary_pricing.tex` | Same-window OLS high–low alpha spreads and seven test decisions |
| Table 5 | `tables/discordant_orders.csv` and `.tex` | Pair adaL and WadaL by window before taking the median alpha and component probabilities in each discordant group |
| Figure 5 | `figures/ff5_alpha_cross_section.pdf` | 200 median within-window FF5 intercepts |
| Figure 6 | `figures/order_changes.pdf` | Before/after probabilities at orders 5, 25, 50 |
| Tables S13, S14 | `tables/scope_217.tex`, `tables/mechanism_217.tex` | Six panels in December windows and relative movement of the observed sums, upper cutoffs, Cauchy terms and the matched maximum |
| Tables S15, S16 | `tables/diagnostics_217.tex`, `tables/robustness_217.tex` | 434 primary FF5 windows, 199 residual and 999 restricted-wild diagnostic draws, 228 annual refinements, 36 penalty comparisons, 38 annual six-month-block sign runs |
| Figure S5 | `figures/rolling_ff5.pdf` | Monthly series of paired combined probabilities |
| Table S17, Figure S6 | `fitted/fitted_null.tex`, `fitted/fitted_power.pdf` | 200 evaluations in each of ten fitted null designs; two fitted panels × five directions × three strengths with 200 paired replications. CSV files include rejection counts and pointwise exact binomial intervals. |
| Table S18 | `tables/rolling_grs.csv` and `.tex` | Classical GRS probabilities recomputed in base R from all 100 excess returns, alongside individual orders and adaptive decisions. GRS has one count per sort |

### Paired windows and GRS

After `prepare`, the `comparisons` stage computes 217 monthly 180-month FF5 windows in each equal-weighted sort and 19 common value-weighted investment year-ends. It reuses completed market jobs. For the high-minus-low trade it regenerates the same 999 signs as the joint tests and refits the scalar regression. Window-level probabilities, spread alphas and factor comparisons are written under `comparisons/`; the two tables are written under `tables/`. The source files for these calculations are under [comparisons/](comparisons/). The generated monthly return/factor inputs stay in the working directory.

The `solver` stage checks the 434 equal-weighted monthly windows, using the saved order sums and the original penalties and signs. It resolves the observed or refitted fits with recorded KKT residual above `(N+T)^(-3)` and writes pre- and post-check probabilities at every order to `comparisons/ff5_180m_solver_check.csv`. Run `comparisons` and `solver` in the same workspace to share the base fits. The full `all` route includes both stages.

`market` enumerates 3,546 unique baseline windows (2,604 primary) with 999 draws and repeats 228 at 1,999 draws. `fitted` uses the two terminal market panels to estimate a fitted zero-alpha DGP, with 2,000 evaluation datasets and 398 independent reference datasets. Table S17 and Figure S6 use the native empirical Cauchy rule on the evaluation datasets. The reference draws are retained for comparison and do not calibrate the published figure. The archived engine computes additional intermediate variants; all paper reports select the inclusive add-one empirical upper tail at every order, the paper's clipping rule, and equal Cauchy weights. Full regeneration involves millions of complete refits. The rolling windows are overlapping; rejection frequencies describe historical decisions.

For revised vintages the same calculations report updated numerical values. Figures are vector PDFs; tables are LaTeX fragments using the manuscript's usual booktabs/float/array/tabularx packages.

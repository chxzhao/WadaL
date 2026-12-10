# WadaL

**Adaptive Whitened L-Statistic Tests for High-Dimensional Factor Pricing Models** · replication code for the second version of the paper

WadaL tests whether the regression intercepts of a panel of excess returns are jointly zero. The R function returns the whitened adaptive test and its unwhitened counterpart on the **same** bootstrap draws. For each candidate order it reports the sum of the largest squared scores, its empirical upper-tail probability and its contribution to the combined test.

[中文说明](README.zh-CN.md) · [Reproduce the paper, exhibit by exhibit](REPRODUCTION.md) · [Simulation](inst/replication/simulation/) · [Empirical application and data links](inst/replication/empirical/)

## Install and test your own panel

Use R 4.2 or later and a C++ toolchain for R (on Windows, Rtools). The R interface uses a compiled QUIC solver and R's matrix routines. Python is needed only for the manuscript's replication drivers.

```r
# Install from GitHub
remotes::install_github("chxzhao/WadaL")

library(WadaL)
set.seed(27)
factors <- matrix(rnorm(60 * 3), 60, 3)
returns <- factors %*% matrix(rnorm(3 * 49), 3, 49) +
           matrix(rnorm(60 * 49), 60, 49)
fit <- wadal_test(returns, factors, B = 39, seed = 48) # small demonstration
fit$orders
fit$WadaL$p.value
fit$adaL$p.value
fit$WadaL$p.component
fit$WadaL$contributions
```

Rows are dates and columns are assets. Supply aligned **excess** returns and factor returns, without an intercept column. In each draw the residuals share one Rademacher sign across assets at a given date; the procedure refits the regressions and variances and re-estimates the whitening transform. For each order it counts bootstrap statistics greater than or equal to the observed statistic, adds one, divides by B + 1, applies the paper's boundary adjustment and combines with equal Cauchy weights. At N = 100 the candidate orders are 5, 25 and 50. To reproduce the exact same draws across R and Python, supply a common B-by-T sign matrix via `signs`. The replication drivers implement the archived production random streams.

## Reproduce the paper

```r
# After installing the Python dependencies in requirements-python.txt:
reproduce_simulation("~/wadal-work/sim", mode = "published")
wadal_signal_energy(model = c(1, 3), N = 200, support = c(1, 200))
reproduce_empirical("~/wadal-work/emp-demo", stage = "smoke")

# Tables 5 and S18, financial regressions and the solver-accuracy check:
# reproduce_empirical("~/wadal-work/market", "prepare", raw_dir = "~/french-data")
# reproduce_empirical("~/wadal-work/market", "comparisons", workers = 4)
# reproduce_empirical("~/wadal-work/market", "solver", workers = 4)

# Full budgets, including bootstrap refits:
# reproduce_simulation("~/wadal-work/sim-full", mode = "full", workers = 8)
# reproduce_empirical("~/wadal-work/market", stage = "all",
#                     raw_dir = "~/french-data", workers = 8)
```

The simulation workflow can rebuild the paper's exhibits from archived **synthetic simulation summaries**, or generate the entire experiment from its seeds. The empirical workflow also reconstructs the paired FF5 windows where adaL and WadaL give different decisions, the GRS benchmark, and the rolling solver-accuracy check. Software release [v0.1.0](https://github.com/chxzhao/WadaL/releases/tag/v0.1.0) accompanies the first version of the paper. Market returns, factors, empirical bootstrap draws and empirical results are excluded from the distribution. Download inputs from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) into an external directory. Source-release identifiers, panel definitions and validation rules are documented in the [empirical guide](inst/replication/empirical/README.md).

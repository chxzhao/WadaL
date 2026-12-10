# Replication checks for the second version of the paper

## Second version of the paper

- The public empirical workflow reconstructed the six panels from the nine French source archives. Using the archived wild-bootstrap banks for the paired-window analysis, all 434 records and all 24 columns of the 180-month FF5 window ledger matched the authors' numerical reference. We also recomputed a complete 999-draw investment window from its seed. All six component probabilities matched exactly and the eight reported joint or maximum probabilities differed by less than `1e-12`.
- Table 5 recovered 81 investment WadaL-only windows, six profitability WadaL-only windows and 23 profitability adaL-only windows. The GRS calculation in Table S18 rejected in 157 investment and 69 profitability windows. Adding CMA and RMW changed the median paired spread alphas by +24.80 and −58.52 basis points per month.
- The rolling solver check independently re-solved the 14 observed and 12,503 bootstrap fits above the published tolerance. In all 434 windows the three empirical component probabilities and the combined WadaL probability were unchanged.
- Model 1's expected whitened energy per unit squared signal declined from 2.91196 to 0.18059. In Model 3 the full-support energy was 3.96250, versus 0.47228 after marginal standardization. The R implementation also matches direct enumeration of all supports in small covariance matrices.

## Results shared with the first version of the paper

- The numerical targets are the Monte Carlo experiments, rolling portfolio application and fitted portfolio designs.
- Using the archived simulation summaries, the published-summary driver regenerated 15 LaTeX table fragments and 24 CSVs byte for byte. All 44,800 plotted curve points in the eight simulation figures matched. Independently reading the 11,200 saved simulation score batches yielded the reported rates, pairings, independent-null cutoffs and sensitivity summaries. Three published seeds were recomputed at the full budget of 199 refits and checked for all seven methods.
- All six portfolio panels were reconstructed from the nine external French archives. The 54 stored array fingerprints matched. The six empirical/fitted tables were reconstructed byte for byte from the archived intermediate records held outside this repository; the four figures matched the reference render at 1.5x. These include the 200 cross-sectional alpha medians, all 70 fitted-null size cells and 80 fitted-power points with their confidence intervals.
- A public R-function check used a 100-asset, 180-month FF5 investment window ending in December 2007. The WadaL and adaL combined probabilities from all 999 refits agreed with the paper to within 1e-12. A second FF5 investment window ending in December 2025 was recomputed in the empirical driver; all seven methods matched. An independent fitted panel reproduced both adaptive probabilities for 15 alternatives. Automated R tests use generated panels, including a non-Gaussian example with more assets than dates.
- Validation used archived simulation summaries and rolling banks, with selected full-budget seed reruns. The full-budget drivers support a fresh run of all designs and windows.

The market inputs and the empirical outputs used for these comparisons are not distributed. The empirical guide gives the source links and vintage checks.

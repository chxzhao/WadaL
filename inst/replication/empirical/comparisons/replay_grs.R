# Recompute the FF5 GRS reference and Table S18 from locally generated inputs.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Supply the comparison-input and table-output directories")
root <- args[1L]
dest <- args[2L]
dir.create(dest, recursive = TRUE, showWarnings = FALSE)
monthly <- read.csv(file.path(root, "monthly_financial_inputs.csv"), check.names = FALSE)
returns <- read.csv(file.path(root, "grs_excess_returns.csv"), check.names = FALSE)
ledger <- read.csv(file.path(root, "ff5_180m_window_comparisons.csv"), check.names = FALSE)
stopifnot(identical(monthly$month, returns$month), !anyDuplicated(monthly$month))
factors <- as.matrix(monthly[paste0("F5_", c("Mkt-RF", "SMB", "HML", "RMW", "CMA"))])
design <- cbind(intercept = 1, factors)

grs_pvalue <- function(x, y) {
    T_periods <- nrow(x)
    N_assets <- ncol(y)
    p_factors <- ncol(x) - 1L
    fit <- lm.fit(x, y)
    alpha <- fit$coefficients[1L, ]
    # The first diagonal entry of (X'X)^(-1) is 1 / T-hat.
    effective_T <- 1 / chol2inv(chol(crossprod(x)))[1L, 1L]
    # Use the residual sum of squares and cross products before dividing by df.
    chol_residuals <- chol(crossprod(fit$residuals))
    scores <- forwardsolve(t(chol_residuals), alpha)
    df2 <- T_periods - N_assets - p_factors
    stat <- df2 / N_assets * effective_T * sum(scores^2)
    pf(stat, df1 = N_assets, df2 = df2, lower.tail = FALSE)
}

counts <- list()
window_results <- list()
for (sort in c("SizeInv100_EW", "SizeOP100_EW")) {
    cells <- startsWith(names(returns), paste0(sort, "|"))
    y <- as.matrix(returns[cells])
    windows <- ledger[ledger$family == sort, ]
    first <- match(windows$window_start, monthly$month)
    last <- match(windows$window_end, monthly$month)
    stopifnot(ncol(y) == 100L, nrow(windows) == 217L, !anyNA(first), !anyNA(last),
              all(last - first + 1L == 180L), all(diff(last) == 1L))
    p_grs <- vapply(seq_along(first), function(i) {
        months <- seq.int(first[i], last[i])
        grs_pvalue(design[months, ], y[months, ])
    }, numeric(1))
    tests <- cbind(unwhitened_5 = windows$unwhitened_p5, whitened_5 = windows$whitened_p5,
                   unwhitened_25 = windows$unwhitened_p25, whitened_25 = windows$whitened_p25,
                   unwhitened_50 = windows$unwhitened_p50, whitened_50 = windows$whitened_p50,
                   adaL = windows$adaL_p, WadaL = windows$WadaL_p, GRS = p_grs)
    reject <- tests < 0.05
    counts[[sort]] <- colSums(reject)
    window_results[[sort]] <- data.frame(family = sort, window_start = windows$window_start,
                                         window_end = windows$window_end, GRS_p = p_grs)
    cat(sort, "\n")
    print(colSums(reject))
    print(table(GRS = reject[, "GRS"], adaL = reject[, "adaL"], WadaL = reject[, "WadaL"]))
}

test <- c("k=5", "k=25", "k=50", "Adaptive", "GRS")
as_columns <- function(v) {
    data.frame(unwhitened = unname(v[c(1, 3, 5, 7, 9)]),
               whitened = unname(v[c(2, 4, 6, 8, 9)]))
}
inv <- as_columns(counts[["SizeInv100_EW"]])
op <- as_columns(counts[["SizeOP100_EW"]])
result <- data.frame(test, inv_raw = inv$unwhitened, inv_white = inv$whitened,
                     op_raw = op$unwhitened, op_white = op$whitened)
# GRS uses the original residual covariance and appears once per sort.
result$inv_white[5L] <- result$op_white[5L] <- NA_integer_
write.csv(result, file.path(dest, "rolling_grs.csv"), row.names = FALSE, na = "")
write.csv(do.call(rbind, window_results), file.path(root, "grs_probabilities.csv"), row.names = FALSE)
rows <- sprintf("%s & %d & %d & %d & %d \\\\", test[1:4], result$inv_raw[1:4],
                result$inv_white[1:4], result$op_raw[1:4], result$op_white[1:4])
writeLines(c("\\begin{tabular}{lrrrr}", "\\toprule",
             " & \\multicolumn{2}{c}{Size--investment} & \\multicolumn{2}{c}{Size--profitability} \\\\",
             "Test & Unwhitened & Whitened & Unwhitened & Whitened \\\\", "\\midrule", rows,
             sprintf("GRS & \\multicolumn{2}{c}{%d} & \\multicolumn{2}{c}{%d} \\\\",
                     result$inv_raw[5], result$op_raw[5]),
             "\\bottomrule", "\\end{tabular}"), file.path(dest, "rolling_grs.tex"))

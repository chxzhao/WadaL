# Expected squared signal for a uniformly chosen support of equal nonzero alphas.
wadal_signal_energy <- function(model = c(1L, 3L), N = 200L, support = c(1L, N)) {
    check_integers <- function(x, name, lower, upper) {
        if (!is.numeric(x) || !length(x) || !is.null(dim(x)) || any(!is.finite(x)) ||
            any(x != floor(x) | x < lower | x > upper))
            stop(name, " must contain integers between ", lower, " and ", upper)
    }
    check_integers(N, "N", 3, .Machine$integer.max)
    if (length(N) != 1L) stop("N must be a single dimension")
    check_integers(support, "support", 1, N)
    if (!is.numeric(model) || !length(model) || any(!model %in% c(1L, 3L)))
        stop("model must be 1 or 3")
    n <- as.double(N)
    pieces <- lapply(model, function(j) {
        if (j == 1L) {
            rho <- 0.7
            diagonal_sum <- (n + (n - 2) * rho^2) / (1 - rho^2)
            off_diagonal_sum <- -2 * (n - 1) * rho / (1 - rho^2)
            marginal <- 1
        } else {
            rho <- 0.6
            diagonal_sum <- n
            # Sum the two off-diagonals at each lag of the AR precision.
            # The closed form equals 2 * sum((n-h) * rho^h, h=1,...,n-1).
            off_diagonal_sum <- 2 * rho * ((n - 1) - n * rho + rho^n) / (1 - rho)^2
            marginal <- (1 - rho^2) * (2 + (n - 2) / (1 + rho^2)) / n
        }
        whitened <- diagonal_sum / n + ((support - 1) / (n - 1)) * (off_diagonal_sum / n)
        data.frame(model = j, N = N, support = support, whitened = whitened,
                   marginal = marginal, ratio = whitened / marginal)
    })
    do.call(rbind, pieces)
}

library(WadaL)
stopifnot(identical(wadal_orders(49), c(5L, 25L)),
          identical(wadal_orders(100), c(5L, 25L, 50L)),
          identical(wadal_orders(400), c(5L, 25L, 50L, 100L, 200L)))
stopifnot(identical(wadal_empirical_p(3, c(2, 3, 4)), .75))
edge <- wadal_cauchy(c(0, 1), 49, 36, 39)
stopifnot(abs(edge$p.value - .5) < 1e-15, edge$epsilon == 1/41)

# A fully specified synthetic panel. The reference numbers were independently
# obtained using the paper's QUIC workhorse and an explicit OLS refit of
# every signed residual panel. No market data or additional package is used.
values <- function(n, state) {
    out <- numeric(n)
    for (i in seq_len(n)) {
        state <- (48271 * state) %% 2147483647
        out[i] <- state / 2147483647 - .5
    }
    out
}
n <- 49L
periods <- 36L
B <- 39L
F <- matrix(values(periods * 2, 17), periods, 2)
Y <- matrix(values(periods * n, 31), periods, n)
Y[, 1:6] <- .3 * Y[, 1:6] + values(periods, 9001)
Y[, 8] <- Y[, 8] + .09
Y[, 3] <- Y[, 3] + .10
signs <- matrix(ifelse(values(B * periods, 199) > 0, 1, -1), B, periods)
fit <- wadal_test(Y, F, signs = signs, keep_bootstrap = TRUE)
close_to <- function(x, y, tolerance = 1e-6) {
    stopifnot(max(abs(as.numeric(x) - as.numeric(y))) < tolerance)
}
close_to(fit$adaL$ordered.sums, c(22.214911858587, 35.692977450410))
close_to(fit$WadaL$ordered.sums, c(23.931805489151, 37.038690601807))
close_to(fit$WadaL$bootstrap[c(1,21,39), ],
         c(27.834107049329, 19.090814269335, 16.784348557710,
           57.779585273123, 40.671184808785, 33.614528239667))
close_to(fit$adaL$p.component, c(21,35)/40, 1e-14)
close_to(fit$WadaL$p.component, c(15,35)/40, 1e-14)
close_to(fit$adaL$p.value, .784782498794, 1e-12)
close_to(fit$WadaL$p.value, .75, 1e-12)

# A large penalty returns the identity whitening matrix. Fit also works for
# an intercept-only model, one custom order, and a predictor with deficient rank.
same <- wadal_test(Y, lambda = 2, signs = signs, orders = 5)
stopifnot(identical(same$adaL, same$WadaL))
set.seed(187)
prior <- .Random.seed
x <- wadal_test(Y, B = 4, orders = 1, seed = 7)
stopifnot(identical(prior, .Random.seed))
singular_fit <- wadal_test(Y, factors = cbind(F, F[, 1]), signs = signs)
stopifnot(all(singular_fit$WadaL$p.component == 1))
stopifnot(inherits(try(wadal_test(Y, B = 4, signs = signs), silent = TRUE), "try-error"))

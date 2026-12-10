library(WadaL)

# Enumerate small supports independently of the trace formula.
n <- 7L
for (model in c(1L, 3L)) {
    lag <- abs(outer(seq_len(n), seq_len(n), "-"))
    sigma <- if (model == 1L) 0.7^lag else solve(0.6^lag)
    precision <- solve(sigma)
    for (m in c(1L, 3L, n)) {
        energy <- wadal_signal_energy(model, n, m)
        sampled <- combn(n, m, FUN = function(i) sum(precision[i, i]) / m)
        stopifnot(isTRUE(all.equal(energy$whitened, mean(sampled))),
                  isTRUE(all.equal(energy$marginal, mean(1 / diag(sigma)))))
    }
}

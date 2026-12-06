# Dates are rows in both the data and the regression design.
positive_integer <- function(x, name) {
    if (!is.numeric(x) || length(x) != 1L || !is.finite(x) ||
        x < 1 || x > .Machine$integer.max || x != floor(x))
        stop(name, " must be a positive integer", call. = FALSE)
    as.integer(x)
}

wadal_orders <- function(N) {
    N <- positive_integer(N, "N")
    if (N < 40L)
        stop("The published dyadic grid requires N >= 40; supply orders explicitly for a smaller panel.")
    last <- floor(log2(N / 20))
    sort(unique(as.integer(c(5, ceiling(N / 2 ^ seq_len(last))))))
}

wadal_empirical_p <- function(observed, bootstrap) {
    if (!is.numeric(observed) || !length(observed) || !is.null(dim(observed)) ||
        any(!is.finite(observed)))
        stop("observed must be a nonempty finite numeric vector")
    if (is.numeric(bootstrap) && is.null(dim(bootstrap)) && length(observed) == 1L)
        bootstrap <- matrix(bootstrap, ncol = 1L)
    if (!is.matrix(bootstrap) || !is.numeric(bootstrap) || nrow(bootstrap) < 1L ||
        ncol(bootstrap) != length(observed) || any(!is.finite(bootstrap)))
        stop("bootstrap must have one row per draw and one column per observed statistic")
    if (!is.null(names(observed)) && !is.null(colnames(bootstrap)) &&
        !identical(names(observed), colnames(bootstrap)))
        stop("bootstrap column names must match observed order names")
    p <- (1 + colSums(sweep(bootstrap, 2L, observed, FUN = ">="))) / (1 + nrow(bootstrap))
    names(p) <- names(observed)
    p
}

wadal_cauchy <- function(p, N, T, B) {
    N <- positive_integer(N, "N")
    T <- positive_integer(T, "T")
    B <- positive_integer(B, "B")
    if (!is.numeric(p) || !length(p) || !is.null(dim(p)) ||
        any(!is.finite(p)) || any(p < 0 | p > 1))
        stop("p must be a nonempty vector of finite probabilities in [0, 1]")
    epsilon <- max(1 / (as.double(N) + T), 1 / (as.double(B) + 2))
    if (epsilon >= .5) stop("N + T must exceed two")
    clipped <- pmin(pmax(p, epsilon), 1 - epsilon)
    terms <- tan(pi * (.5 - clipped)) / length(p)
    statistic <- sum(terms)
    list(p.value = atan2(1, statistic) / pi, statistic = statistic,
         p.component = p, p.clipped = clipped, contributions = terms,
         epsilon = epsilon)
}

as_panel <- function(x, name) {
    x <- as.matrix(x)
    if (!is.numeric(x) || any(!is.finite(x)))
        stop(name, " must contain only finite numeric observations")
    storage.mode(x) <- "double"
    x
}

date_signs <- function(B, periods, seed) {
    if (!is.null(seed)) {
        if (!is.numeric(seed) || length(seed) != 1L || !is.finite(seed) ||
            seed != floor(seed) || abs(seed) > .Machine$integer.max)
            stop("seed must be an integer in the range supported by set.seed")
        present <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
        if (present) old <- get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
        on.exit(if (present) assign(".Random.seed", old, envir = .GlobalEnv) else
                    rm(".Random.seed", envir = .GlobalEnv))
        set.seed(seed)
    }
    matrix(2L * sample.int(2L, as.double(B) * periods, replace = TRUE) - 3L,
           nrow = B, ncol = periods)
}

# The connected components of |R_ij| > lambda give the exact decomposition of
# the off-diagonal graphical-lasso objective (Mazumder and Hastie, 2012).
# Cross-block precision entries vanish, and their KKT inequalities then hold
# by construction. A 2-by-2 block has the explicit soft-thresholded covariance.
whiten_scores <- function(correlation, score, lambda) {
    adjacent <- abs(correlation) > lambda
    diag(adjacent) <- FALSE
    remaining <- rowSums(adjacent) > 0L
    whitened <- score
    while (any(remaining)) {
        frontier <- which(remaining)[1L]
        remaining[frontier] <- FALSE
        block <- frontier
        while (length(frontier)) {
            frontier <- which(remaining & rowSums(adjacent[, frontier, drop = FALSE]) > 0L)
            remaining[frontier] <- FALSE
            block <- c(block, frontier)
        }
        block <- sort(block)
        sample_r <- correlation[block, block, drop = FALSE]
        if (length(block) == 2L) {
            r <- sign(sample_r[1L, 2L]) * (abs(sample_r[1L, 2L]) - lambda)
            # Eigenvectors of the fitted covariance are (1,1) and (1,-1).
            v <- score[block]
            mean_mode <- (v[1L] + v[2L]) / (2 * sqrt(1 + r))
            difference_mode <- (v[1L] - v[2L]) / (2 * sqrt(1 - r))
            whitened[block] <- c(mean_mode + difference_mode, mean_mode - difference_mode)
        } else {
            solution <- .Call(C_wadal_quic, sample_r, lambda)
            precision <- (solution[[1L]] + t(solution[[1L]])) / 2
            covariance <- (solution[[2L]] + t(solution[[2L]])) / 2
            gradient <- sample_r - covariance
            nonzero <- abs(precision) > 1e-9
            error <- pmax(abs(gradient) - lambda, 0)
            error[nonzero] <- abs(gradient[nonzero] + lambda * sign(precision[nonzero]))
            diag(error) <- abs(diag(gradient))
            if (!all(is.finite(error)) || max(error) > 1e-4 ||
                max(abs(precision %*% covariance - diag(length(block)))) > 1e-4)
                stop("Graphical-lasso optimality or inverse check failed")
            eigen_fit <- eigen(precision, symmetric = TRUE)
            if (any(eigen_fit$values <= 0))
                stop("Graphical-lasso precision is not positive definite")
            whitened[block] <- eigen_fit$vectors %*%
                (sqrt(eigen_fit$values) * crossprod(eigen_fit$vectors, score[block]))
        }
    }
    whitened
}

ordered_statistics <- function(numerator, covariance, lambda, orders) {
    sd <- sqrt(pmax(diag(covariance), 0))
    if (any(sd == 0)) return(matrix(0, length(orders), 2L))
    raw <- numerator / sd
    correlation <- covariance / tcrossprod(sd)
    diag(correlation) <- 1
    white <- whiten_scores(correlation, raw, lambda)
    ordered_sum <- function(z) cumsum(sort(z ^ 2, decreasing = TRUE))[orders]
    cbind(adaL = ordered_sum(raw), WadaL = ordered_sum(white))
}

wadal_test <- function(returns, factors = NULL, B = 999L, orders = NULL,
                       lambda = NULL, signs = NULL, seed = NULL,
                       keep_bootstrap = FALSE) {
    Y <- as_panel(returns, "returns")
    periods <- nrow(Y)
    N <- ncol(Y)
    if (N < 2L || periods < 2L) stop("Provide at least two dates and two assets")
    if (is.null(factors)) factors <- matrix(numeric(), periods, 0L)
    F <- as_panel(factors, "factors")
    if (nrow(F) != periods) stop("Factors and returns must have the same number of dates")
    X <- cbind(1, F)
    df <- periods - ncol(X)
    if (df <= 0) stop("Insufficient dates for residual degrees of freedom")
    if (is.null(orders)) orders <- wadal_orders(N)
    if (!is.numeric(orders) || !length(orders) || any(!is.finite(orders)) ||
        any(orders != floor(orders) | orders < 1 | orders > N) || anyDuplicated(orders))
        stop("orders must be distinct integers between one and N")
    orders <- as.integer(orders)
    if (is.null(lambda)) lambda <- 1.5 * sqrt(log(N) / periods)
    if (length(lambda) != 1L || !is.numeric(lambda) || !is.finite(lambda) || lambda <= 0)
        stop("lambda must be a finite positive number")
    if (!is.logical(keep_bootstrap) || length(keep_bootstrap) != 1L || is.na(keep_bootstrap))
        stop("keep_bootstrap must be TRUE or FALSE")
    if (!is.null(signs)) {
        if (!is.null(seed)) stop("Choose either seed or an explicit signs matrix")
        if (!is.matrix(signs) || !is.numeric(signs) || ncol(signs) != periods ||
            nrow(signs) < 1 || any(!is.finite(signs)) || any(abs(signs) != 1))
            stop("signs must be a B-by-T numeric matrix of -1 and +1")
        if (missing(B)) B <- nrow(signs)
    }
    B <- positive_integer(B, "B")
    if (is.null(signs)) signs <- date_signs(B, periods, seed)
    if (nrow(signs) != B) stop("nrow(signs) must equal B")
    methods <- c("adaL", "WadaL")
    order_names <- as.character(orders)
    observed <- matrix(0, length(orders), 2L, dimnames = list(order_names, methods))
    bank <- array(0, c(B, length(orders), 2L), dimnames = list(NULL, order_names, methods))
    design <- qr(X)
    if (design$rank == ncol(X)) {
        h <- rep(1, periods)
        if (ncol(F)) h <- qr.resid(qr(F), h)
        h <- h / sqrt(sum(h ^ 2))
        residuals <- qr.resid(design, Y)
        # Detect exactly constant response columns, whose OLS residuals can
        # otherwise contain roundoff when the response is entirely fitted.
        is_constant <- vapply(seq_len(N), function(i) all(Y[, i] == Y[1L, i]), logical(1L))
        if (any(is_constant)) residuals[, is_constant] <- 0
        gram <- crossprod(residuals)
        observed[,] <- ordered_statistics(drop(crossprod(h, Y)), gram / df, lambda, orders)
        Q <- qr.Q(design)
        for (b in seq_len(B)) {
            wild <- residuals * signs[b, ]
            projected <- crossprod(Q, wild)
            # For date signs D, (DE)'(I-QQ')(DE) = E'E - (Q'DE)'(Q'DE).
            covariance <- (gram - crossprod(projected)) / df
            bank[b, , ] <- ordered_statistics(drop(crossprod(h, wild)), covariance, lambda, orders)
        }
    }
    result <- list()
    for (method in methods) {
        refits <- matrix(bank[, , method], nrow = B, ncol = length(orders),
                         dimnames = list(NULL, order_names))
        statistic <- setNames(as.numeric(observed[, method]), order_names)
        combined <- wadal_cauchy(wadal_empirical_p(statistic, refits), N, periods, B)
        combined$ordered.sums <- statistic
        if (keep_bootstrap) combined$bootstrap <- refits
        result[[method]] <- combined
    }
    result$orders <- orders
    result$B <- B
    result$N <- N
    result$T <- periods
    result$lambda <- lambda
    result
}

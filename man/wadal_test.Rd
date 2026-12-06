\name{wadal_test}
\alias{wadal_test}
\title{Test the Joint Null of Zero Pricing Errors}
\usage{
wadal_test(returns, factors = NULL, B = 999L, orders = NULL,
           lambda = NULL, signs = NULL, seed = NULL,
           keep_bootstrap = FALSE)
}
\arguments{
\item{returns}{Finite numeric matrix or data frame of excess returns, dates in rows
and assets in columns. The units must agree across the input series.}
\item{factors}{Finite numeric factor observations in the same row order as
\code{returns}, without an intercept. A vector represents a single factor.
The default gives an intercept-only model.}
\item{B}{Number of residual wild-bootstrap draws. The Monte Carlo study uses
199 and the main rolling analysis uses 999. With \code{signs} supplied and
\code{B} omitted, the number of rows of \code{signs} is used.}
\item{orders}{Distinct integers between 1 and the asset count. The default is
\code{wadal_orders(ncol(returns))}. A user-specified grid defines a different
ordered-sum test.}
\item{lambda}{Positive off-diagonal penalty for the inverse residual correlation
matrix; the paper's numerical choice and default is
\eqn{1.5\sqrt{\log(N)/T}}. The same penalty applies in each refit.}
\item{signs}{Optional numeric matrix with \code{B} rows and one column per
date, filled with -1 and +1. Each date's sign is shared by every asset,
method and candidate order in that draw.}
\item{seed}{Optional integer seed for R's sign generator. When supplied,
the caller's random state is restored. Set either \code{seed} or \code{signs}.}
\item{keep_bootstrap}{Logical; retain both matrices of refitted ordered sums.}
}
\description{Compute the whitened adaptive L-statistic test (WadaL) and its
unwhitened counterpart (adaL) for a linear factor pricing model on a common
wild-bootstrap bank.}
\details{The restricted null eliminates the intercept. Each draw multiplies
the unrestricted residual vector by one Rademacher sign per date and refits
the regressions, residual variances, and the graphical lasso for WadaL.
The implementation projects the signed residuals on the original factor
design. This yields the same intercept and residual covariance as adding
the fitted factor contribution with zero intercept and refitting OLS.
Both methods sum the largest squared scores, evaluate inclusive add-one
empirical upper tails, and combine the boundary-adjusted probabilities with
equal Cauchy weights. WadaL applies the principal symmetric square root of
the fitted precision matrix to the marginal intercept t-statistics.
For a rank-deficient design or a fit with a zero residual variance, the
score vector for the affected fit is zero. Solver failures are reported.
At nominal level \eqn{u} the rule rejects when \code{p.value < u}.}
\value{A list with \code{WadaL} and \code{adaL} results. Each contains the
combined \code{p.value}, Cauchy \code{statistic}, \code{ordered.sums},
empirical \code{p.component}, \code{p.clipped}, weighted
\code{contributions}, and \code{epsilon}. With \code{keep_bootstrap=TRUE},
\code{bootstrap} has one row per draw and one column per order.
Other elements are \code{orders}, \code{B}, \code{N}, \code{T}, and \code{lambda}.}
\seealso{\code{\link{wadal_orders}}, \code{\link{wadal_empirical_p}},
\code{\link{wadal_cauchy}}}
\examples{
set.seed(12)
factors <- matrix(rnorm(60 * 2), 60, 2)
returns <- factors \%*\% matrix(rnorm(2 * 40), 2, 40) +
           matrix(rnorm(60 * 40), 60, 40)
fit <- wadal_test(returns, factors, B = 39, seed = 7)
fit$WadaL$p.value
fit$WadaL$p.component
}

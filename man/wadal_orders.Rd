\name{wadal_orders}
\alias{wadal_orders}
\alias{wadal_empirical_p}
\alias{wadal_cauchy}
\title{Candidate Orders, Empirical Upper Tails and the Equal-Weight Cauchy Rule}
\usage{
wadal_orders(N)
wadal_empirical_p(observed, bootstrap)
wadal_cauchy(p, N, T, B)
}
\arguments{
\item{N}{Number of assets. The published dyadic construction uses at least 40.}
\item{observed}{Vector of observed sums, with one entry per order.}
\item{bootstrap}{Numeric matrix of refitted sums, with the same column order
as \code{observed}, excluding the original observation. For one order, a
vector is accepted.}
\item{p}{Vector of component probabilities.}
\item{T}{Number of dates.}
\item{B}{Number of refits used to compute the component probabilities.}
}
\description{Compute the grid and the two calibration operations used by
\code{wadal_test}.}
\details{The grid contains order 5 and
\eqn{\lceil 2^{-j}N\rceil} for
\eqn{1\le j\le\lfloor\log_2(N/20)\rfloor}. The empirical upper tail
adds one to the number of bootstrap values greater than or equal to
the observed value and divides by \eqn{B+1}. For the combination,
\eqn{\epsilon=\max\{1/(N+T),1/(B+2)\}} and each probability is restricted
to \eqn{[\epsilon,1-\epsilon]}.}
\value{\code{wadal_orders} returns the increasing integer grid.
\code{wadal_empirical_p} returns one probability per input order.
\code{wadal_cauchy} returns \code{statistic} (mean of the Cauchy terms),
\code{p.value} (its standard Cauchy upper tail), input \code{p.component},
boundary-adjusted \code{p.clipped}, additive weighted \code{contributions}
and the boundary \code{epsilon}.}
\examples{
wadal_orders(400)
p <- wadal_empirical_p(c(6, 12), rbind(c(3, 12), c(6, 11), c(8, 13)))
wadal_cauchy(p, N = 49, T = 60, B = 3)
}

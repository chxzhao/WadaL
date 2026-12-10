\name{wadal_signal_energy}
\alias{wadal_signal_energy}
\title{Population signal energy in the deterministic covariance models}
\usage{
wadal_signal_energy(model = c(1L, 3L), N = 200L, support = c(1L, N))
}
\arguments{
\item{model}{One or both deterministic covariance designs, 1 and 3.}
\item{N}{Number of assets, at least three.}
\item{support}{Number or vector of numbers of nonzero pricing errors, from one to \code{N}.}
}
\description{Calculate expected squared signal energy for equal nonzero pricing errors on a uniformly chosen support. Model 1 has AR(1) covariance with correlation 0.7. Model 3 has AR(1) precision with correlation 0.6.}
\details{For precision matrix \eqn{\Omega} and support size \eqn{m}, the whitened energy per unit squared signal is the mean diagonal of \eqn{\Omega} plus \eqn{(m-1)/N/(N-1)} times the sum of its off-diagonal entries. The marginal energy is the mean of the reciprocals of the asset variances.}
\value{A data frame with one row per model and support size. \code{whitened} and \code{marginal} give the two energies relative to squared signal before standardization. \code{ratio} is whitened divided by marginal.}
\examples{
wadal_signal_energy()
wadal_signal_energy(3, N = 200, support = c(5, 50, 200))
}

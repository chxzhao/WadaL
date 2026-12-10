\name{reproduce_simulation}
\alias{reproduce_simulation}
\alias{reproduce_empirical}
\title{Reproduce the Monte Carlo experiments and the rolling portfolio application}
\usage{
reproduce_simulation(output_dir, mode = c("published", "smoke", "full", "collect"),
  workers = 1L, config = NULL, python = Sys.getenv("WADAL_PYTHON", "python3"))

reproduce_empirical(output_dir, stage = c("smoke", "prepare", "market", "fitted",
  "diagnostics", "tables", "comparisons", "solver", "all"), raw_dir = NULL, workers = 1L,
  allow_revised_data = FALSE, case = NULL, python = Sys.getenv("WADAL_PYTHON", "python3"))
}
\arguments{
\item{output_dir}{Writable directory for generated outputs and intermediate files, outside the installed package.}
\item{mode}{Use archived simulation summaries to rebuild exhibits, run a quick synthetic example, generate full simulation draws, or collect completed experiments.}
\item{workers}{Positive integer number of parallel workers for the scientific driver.}
\item{config}{Optional single simulation configuration identifier when computing an individual configuration.}
\item{python}{Python executable with the dependencies listed in the replication guide.}
\item{case}{Optional market window or fitted design identifier for an individual published-budget calculation.}
\item{stage}{Select the synthetic smoke test, input preparation, rolling tests, fitted experiments, diagnostics, exhibit production, FF5 comparisons (Tables 5 and S18), the FF5 solver check, or the complete workflow.}
\item{raw_dir}{Directory containing separately obtained Kenneth French Data Library files.}
\item{allow_revised_data}{Opt in to using revised source data when the vintage differs from the manuscript's matched sample.}
}
\description{Execute the drivers for Sections 3 and 4 and Appendix G of the paper. The fitted-portfolio Monte Carlo experiments depend on market inputs and are run by the empirical driver.}
\value{Invisibly returns the absolute output directory after the selected stage succeeds. For the names and dependencies of each output, see the replication guides delivered with the package.}
\examples{
\donttest{
# Paths to the installed drivers and their input descriptions:
system.file("replication", "simulation", package = "WadaL")
system.file("replication", "empirical", package = "WadaL")
}
}

# Run from a repository checkout or supply the installed package's simulation directory.
# python selects the interpreter that owns NumPy, SciPy, threadpoolctl, pandas, matplotlib.
reproduce_simulation <- function(output_dir, mode = c("published", "smoke", "full", "collect"),
                                 workers = 1L, config = NULL,
                                 python = Sys.getenv("WADAL_PYTHON", "python3"),
                                 script_dir = NULL) {
  mode <- match.arg(mode)
  if (is.null(script_dir)) {
    candidates <- c(system.file("replication", "simulation", package = "WadaL"),
                    file.path("inst", "replication", "simulation"),
                    file.path("replication", "simulation"), ".")
    candidates <- candidates[nzchar(candidates)]
    script_dir <- candidates[file.exists(file.path(candidates, "reproduce.py"))][1L]
  }
  if (!length(script_dir) || is.na(script_dir)) stop("Cannot locate the simulation driver")
  if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)
  driver <- normalizePath(file.path(script_dir, "reproduce.py"), mustWork = TRUE)
  out <- normalizePath(output_dir, mustWork = TRUE)
  args <- c(shQuote(driver), mode, "--output", shQuote(out), "--workers", as.character(workers))
  if (!is.null(config)) args <- c(args, "--config", shQuote(config))
  status <- system2(python, args)
  if (status != 0L) stop("Monte Carlo replication failed (exit ", status, ")")
  invisible(out)
}

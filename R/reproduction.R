# Drivers for the paper's numerical experiments. Installed workflows are
# read-only; inputs, results and independently compiled solvers go elsewhere.
.wadal_path <- function(path, name, must_exist = FALSE) {
  if (!is.character(path) || length(path) != 1L || is.na(path) || !nzchar(path)) {
    stop(name, " must be a nonempty path", call. = FALSE)
  }
  path <- path.expand(path)
  if (!must_exist && !dir.exists(path) && !dir.create(path, recursive = TRUE)) {
    stop("Could not create ", path, call. = FALSE)
  }
  if (!dir.exists(path)) stop("Directory not found: ", path, call. = FALSE)
  normalizePath(path, winslash = "/", mustWork = TRUE)
}

.wadal_python <- function(python) {
  if (!is.character(python) || length(python) != 1L || is.na(python) || !nzchar(python)) {
    stop("Supply a Python executable in 'python' or WADAL_PYTHON", call. = FALSE)
  }
  path <- unname(Sys.which(python))
  if (!nzchar(path)) stop("Python executable not found: ", python, call. = FALSE)
  path
}

.wadal_workers <- function(workers) {
  if (!is.numeric(workers) || length(workers) != 1L || !is.finite(workers) ||
      workers < 1 || workers != floor(workers) || workers > .Machine$integer.max) {
    stop("workers must be a positive integer", call. = FALSE)
  }
  as.character(as.integer(workers))
}

.wadal_run <- function(module, script, args, output_dir, python) {
  driver <- system.file("replication", module, script, package = "WadaL", mustWork = TRUE)
  package_dir <- normalizePath(system.file(package = "WadaL"), winslash = "/")
  if (identical(output_dir, package_dir) || startsWith(output_dir, paste0(package_dir, "/"))) {
    stop("Choose an output directory outside the installed R package", call. = FALSE)
  }
  status <- system2(.wadal_python(python), args = vapply(c(driver, args), shQuote, character(1L)),
                    env = "PYTHONDONTWRITEBYTECODE=1")
  if (status != 0L) stop(module, " reproduction exited with status ", status, call. = FALSE)
  invisible(output_dir)
}

reproduce_simulation <- function(output_dir, mode = c("published", "smoke", "full", "collect"),
                                 workers = 1L, config = NULL,
                                 python = Sys.getenv("WADAL_PYTHON", "python3")) {
  mode <- match.arg(mode)
  output_dir <- .wadal_path(output_dir, "output_dir")
  args <- c(mode, "--output", output_dir, "--workers", .wadal_workers(workers))
  if (!is.null(config)) {
    if (!is.character(config) || length(config) != 1L || is.na(config) || !nzchar(config)) {
      stop("config must identify a single simulation configuration", call. = FALSE)
    }
    args <- c(args, "--config", config)
  }
  .wadal_run("simulation", "reproduce.py", args, output_dir, python)
}

reproduce_empirical <- function(output_dir, stage = c("smoke", "prepare", "market", "fitted",
                                "diagnostics", "tables", "comparisons", "solver", "all"), raw_dir = NULL, workers = 1L,
                                allow_revised_data = FALSE, case = NULL,
                                python = Sys.getenv("WADAL_PYTHON", "python3")) {
  stage <- match.arg(stage)
  output_dir <- .wadal_path(output_dir, "output_dir")
  args <- c(stage, "--output-dir", output_dir, "--workers", .wadal_workers(workers))
  if (!is.null(raw_dir)) args <- c(args, "--raw-dir", .wadal_path(raw_dir, "raw_dir", TRUE))
  if (!is.logical(allow_revised_data) || length(allow_revised_data) != 1L || is.na(allow_revised_data)) {
    stop("allow_revised_data must be TRUE or FALSE", call. = FALSE)
  }
  if (!is.null(case)) {
    if (!(stage %in% c("market", "fitted")) || !is.character(case) ||
        length(case) != 1L || is.na(case) || !nzchar(case)) {
      stop("case must name one case in the market or fitted stage", call. = FALSE)
    }
    args <- c(args, "--case", case)
  }
  if (allow_revised_data) args <- c(args, "--allow-revised-data")
  .wadal_run("empirical", "run.py", args, output_dir, python)
}

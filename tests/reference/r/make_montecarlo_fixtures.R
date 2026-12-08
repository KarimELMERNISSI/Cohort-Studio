# Reference values for the Monte Carlo p-value of the missing-data scan (biostats.missing), from R:
#
# - stats::chisq.test: Pearson's statistic of a table and its chi-square approximation, then, with
#   simulate.p.value = TRUE, its p-value from random tables with the table's margins (Patefield's algorithm,
#   r2dtable; the observed table counted with them: (1 + k) / (B + 1)). B is 1,000,000 here, so that the reference's
#   own Monte Carlo error is small beside that of the application's drawing (9,999 tables, or fewer when it stops).
# - MChtest::MCbound("BC"): the valid p-value at each point where a drawing can end when it stops at the Smax-th
#   random table that reaches the statistic, or at Nmax tables (Besag and Clifford 1991; Fay, Kim and Hachey 2007):
#   first a small boundary (Nmax = 999, Smax = 50; a tenth of the points), then the application's own (Nmax = 9,999,
#   Smax = 500), each under a time limit.
#
# Usage: Rscript tests/reference/r/make_montecarlo_fixtures.R <output directory>
# Needs the jsonlite package, and MChtest for the second part. When the package is absent or a boundary is not
# computed, the file is still written, with the reason in place of the boundary (boundary_error,
# boundary_small_error): the comparison then fails with that reason, and is not lost without a sign. Run by the
# manual workflow .github/workflows/r-fixtures.yml; the values are compared by
# tests/biostats_layer/test_montecarlo_r_parity.py.

args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args) >= 1) args[[1]] else "tests/reference/fixtures/montecarlo"
dir.create(out, recursive = TRUE, showWarnings = FALSE)

tables_drawn <- 1000000

# Each table has two columns: of the rows of each level of a predictor (rows), those where the target is missing
# (missing) and the others. The first five are the tables of tests/biostats_layer/test_missing_scan_rules.py; the
# next four are tables of the tutorial cohort and of that file's sparse frame; the last two have 150 levels among 600
# rows, most of one or two rows.
five <- c(2, 3, 5, 10, 20)
cases <- list(
  list(name = "five levels, an association", rows = five, missing = c(2, 2, 1, 2, 1)),
  list(name = "five levels, just under 0.05", rows = five, missing = c(0, 2, 1, 4, 1)),
  list(name = "five levels, just above 0.05", rows = five, missing = c(2, 1, 1, 2, 2)),
  list(name = "five levels, a weak association", rows = five, missing = c(1, 0, 1, 3, 3)),
  list(name = "five levels, no association", rows = five, missing = c(1, 1, 1, 2, 3)),
  list(
    name = "ten levels, eight of one row",
    rows = c(1, 1, 1, 1, 1, 1, 1, 1, 96, 96),
    missing = c(1, 1, 0, 0, 0, 0, 0, 0, 27, 18)
  ),
  list(
    name = "tutorial: nt_probnp_pg_ml by site",
    rows = c(1, 2, 3, 2, 242, 244, 315, 397),
    missing = c(1, 1, 2, 0, 42, 37, 62, 53)
  ),
  list(
    name = "tutorial: hba1c_pct by site",
    rows = c(1, 2, 2, 3, 242, 244, 315, 397),
    missing = c(1, 1, 0, 1, 60, 50, 78, 75)
  ),
  list(
    name = "tutorial: egfr_ml_min_1_73m2 by sex",
    rows = c(1, 1, 1, 1, 1, 1, 1, 1, 489, 709),
    missing = c(0, 0, 0, 0, 0, 0, 0, 0, 28, 33)
  ),
  list(
    name = "150 levels, no association",
    rows = c(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 6, 6, 6, 7,
    7, 8, 13, 15, 15, 15, 15, 42, 49, 86, 93),
    missing = c(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 0, 0, 0, 0, 0, 1, 1, 2, 0, 0, 0, 0, 1, 2, 2, 2, 1, 1, 1,
    0, 3, 2, 3, 1, 3, 5, 5, 8, 13, 21, 27)
  ),
  list(
    name = "150 levels, an association",
    rows = c(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 8, 8, 9,
    9, 9, 10, 11, 11, 12, 16, 25, 52, 61, 100),
    missing = c(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 0,
    0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 2, 2, 2, 2, 3, 3, 2, 3,
    1, 1, 2, 1, 4, 4, 4, 6, 9, 7, 18, 24)
  )
)

tables <- lapply(cases, function(case) {
  stopifnot(length(case$rows) == length(case$missing), all(case$missing <= case$rows), all(case$rows >= 1))
  counts <- cbind(case$rows - case$missing, case$missing)
  # the approximation warns that it may be incorrect on these tables: the reason they are drawn
  approximation <- suppressWarnings(chisq.test(counts, correct = FALSE))
  set.seed(20260101)
  simulated <- chisq.test(counts, simulate.p.value = TRUE, B = tables_drawn)
  # R gives no degrees of freedom when it has simulated: with a zero margin it falls back on the approximation, and
  # the number of tables drawn would be written beside a p-value that was not simulated
  stopifnot(is.na(simulated$parameter))
  stopifnot(isTRUE(all.equal(unname(simulated$statistic), unname(approximation$statistic))))
  list(
    name = case$name,
    rows = case$rows,
    missing = case$missing,
    statistic = unname(approximation$statistic),
    df = unname(approximation$parameter),
    p_approximation = approximation$p.value,
    p_simulated = simulated$p.value,
    tables_drawn = tables_drawn
  )
})

# The p-value at each point where a drawing can end: S tables reaching the statistic among N drawn. The object is
# checked before it is written (one point for each number of tables drawn up to Nmax, and for each number reaching
# the statistic under Smax: Nmax + 1 points), and a failure gives its reason in place of the boundary
mchtest_boundary <- function(nmax, smax, seconds) {
  tryCatch(
    {
      setTimeLimit(elapsed = seconds, transient = TRUE)
      bound <- MChtest::MCbound("BC", c(Nmax = nmax, Smax = smax))
      setTimeLimit(elapsed = Inf)
      stopifnot(
        length(bound$S) == nmax + 1, length(bound$N) == nmax + 1, length(bound$p.value) == nmax + 1,
        all(is.finite(bound$p.value))
      )
      list(
        package = paste("MChtest", as.character(utils::packageVersion("MChtest"))),
        Nmax = nmax,
        Smax = smax,
        S = as.vector(bound$S),
        N = as.vector(bound$N),
        p_value = as.vector(bound$p.value)
      )
    },
    error = function(e) {
      setTimeLimit(elapsed = Inf)
      cat("MChtest's boundary was not computed (Nmax =", nmax, "):", conditionMessage(e), "\n")
      list(error = conditionMessage(e))
    }
  )
}

reference <- list(generated_by = R.version.string, tables = tables)
# the small boundary first, under its own limit of 300 seconds: a comparison with MChtest then exists if the large
# one, of ten times the points and with two confidence limits searched at each, runs out of time (900 seconds). A
# boundary that ran out of time leaves its reason in the file, and the script goes on
for (key in c("boundary_small", "boundary")) {
  small <- key == "boundary_small"
  bound <- mchtest_boundary(if (small) 999 else 9999, if (small) 50 else 500, if (small) 300 else 900)
  if (is.null(bound$error)) reference[[key]] <- bound else reference[[paste0(key, "_error")]] <- bound$error
}
jsonlite::write_json(
  reference,
  file.path(out, "montecarlo_reference.json"),
  auto_unbox = TRUE, digits = NA, na = "string", pretty = TRUE
)
cat("Wrote", file.path(out, "montecarlo_reference.json"), "\n")

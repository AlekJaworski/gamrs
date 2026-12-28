#!/usr/bin/env Rscript
# gam() and bam() with more coefficients than rows. Run from the repo root.
suppressMessages({library(mgcv); library(jsonlite)})

args <- commandArgs(trailingOnly = TRUE)
FIX <- if (length(args)) args[1] else "tests/fixtures"

case <- function(n, p, k, family = "gaussian", method = "REML") {
  set.seed(n + p)
  d <- as.data.frame(matrix(round(runif(n * p), 4), n))
  d$y <- round(2 * d$V1 + rnorm(n, 0, 0.3), 4)
  f <- as.formula(paste("y ~", paste(sprintf("s(V%d, bs = 'cr', k = %d)", 1:p, k), collapse = "+")))
  fam <- if (family == "t-dist") scat() else gaussian()
  m <- if (method == "fREML") bam(f, data = d, family = fam, method = method) else
    gam(f, data = d, family = fam, method = method)
  list(x = unname(as.matrix(d[1:p])), y = d$y, k = k, family = family, method = method,
       edf = sum(m$edf), fitted = as.numeric(fitted(m)))
}
cases <- list(case(40, 5, 10), case(12, 3, 6), case(15, 2, 10),
              case(66, 9, 12), case(66, 9, 12, method = "fREML"), case(12, 3, 6, method = "fREML"))
write_json(list(cases = cases, mgcv = as.character(packageVersion("mgcv"))),
           file.path(FIX, "more_coefficients_than_rows.json"), auto_unbox = TRUE, digits = NA)

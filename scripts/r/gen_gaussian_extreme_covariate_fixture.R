#!/usr/bin/env Rscript
# gam(method = "REML") where two rows' covariate is tens of thousands of times
# the rest and the smooths are flat, so REML sends their smoothing parameters
# towards infinity. Run from the repo root.
suppressMessages({library(mgcv); library(jsonlite)})

args <- commandArgs(trailingOnly = TRUE)
FIX <- if (length(args)) args[1] else "tests/fixtures"

cases <- lapply(c(3, 5), function(seed) {
  set.seed(seed)
  n <- 400
  x1 <- round(rnorm(n, 1500, 400))
  x2 <- round(exp(rnorm(n, 8.7, 0.4)))
  x2[c(17, 230)] <- c(2.7e8, 3.9e8)
  y <- round(rnorm(n, 0, 1.2), 4)
  m <- gam(y ~ s(x1, bs = "cr", k = 4) + s(x2, bs = "cr", k = 4), method = "REML")
  stopifnot(m$outer.info$conv == "full convergence")
  list(x1 = x1, x2 = x2, y = y, reml = as.numeric(m$gcv.ubre), edf = sum(m$edf),
       fitted = as.numeric(fitted(m)), se = as.numeric(predict(m, se.fit = TRUE)$se.fit))
})
write_json(list(k = 4, cases = cases, mgcv = as.character(packageVersion("mgcv"))),
           file.path(FIX, "gaussian_extreme_covariate.json"), auto_unbox = TRUE, digits = NA)

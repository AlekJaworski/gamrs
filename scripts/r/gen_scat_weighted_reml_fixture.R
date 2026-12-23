#!/usr/bin/env Rscript
# Prior-weighted scat by gam(method = "REML"), on a covariate with few values
# and on a continuous one, with a response far from unit scale. Run from the
# repo root.
suppressMessages({library(mgcv); library(jsonlite)})

args <- commandArgs(trailingOnly = TRUE)
FIX <- if (length(args)) args[1] else "tests/fixtures"

set.seed(20261222)
n <- 600
few <- sample(1:12, n, TRUE)
many <- round(runif(n), 5)
w <- round(runif(n, 0.5, 2), 3)
noise <- rt(n, 5)
cases <- lapply(list(few = few, many = many), function(x) {
  y <- round(40 * sin(5 * x / max(x)) + 12 * noise, 4)
  m <- gam(y ~ s(x, bs = "cr", k = 9), family = scat(), weights = w, method = "REML")
  list(x = x, y = y, fitted = as.numeric(fitted(m)), edf = sum(m$edf), reml = as.numeric(m$gcv.ubre))
})
write_json(list(weights = w, cases = cases, mgcv = as.character(packageVersion("mgcv"))),
           file.path(FIX, "scat_weighted_reml.json"), auto_unbox = TRUE, digits = NA)

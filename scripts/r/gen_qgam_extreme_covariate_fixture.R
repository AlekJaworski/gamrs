#!/usr/bin/env Rscript
# qgam() where one row's covariate is thousands of times the rest: that row
# alone informs a coefficient, and its ELF weight goes to 0 on the way to the
# fit. Run from the repo root.
suppressMessages({library(qgam); library(jsonlite)})

args <- commandArgs(trailingOnly = TRUE)
FIX <- if (length(args)) args[1] else "tests/fixtures"

set.seed(7)
n <- 400
x1 <- round(runif(n), 4)
x2 <- round(exp(rnorm(n, 9, 0.6)))
x2[17] <- 4e8
y <- round(sin(5 * x1) + 0.4 * log(pmin(x2, 1e5) / 8000) + 0.5 * rt(n, 4), 4)
y[17] <- 4
d <- data.frame(x1, x2, y)
cases <- lapply(c(0.1, 0.9), function(tau) {
  m <- suppressWarnings(qgam(y ~ s(x1, bs = "cr", k = 8) + s(x2, bs = "cr", k = 8), data = d,
                             qu = tau, control = list(progress = "none")))
  list(tau = tau, log_sigma = as.numeric(m$family$getTheta()), fitted = as.numeric(m$linear.predictors),
       reml = as.numeric(m$gcv.ubre), edf = sum(m$edf))
})
write_json(list(x1 = x1, x2 = x2, y = y, k = 8, cases = cases,
                qgam = as.character(packageVersion("qgam"))),
           file.path(FIX, "qgam_extreme_covariate.json"), auto_unbox = TRUE, digits = NA)

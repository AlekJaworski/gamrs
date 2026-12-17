#!/usr/bin/env Rscript
# REML of the families whose log-likelihood has a term that only the data
# decide: log(y!) for Poisson, log choose(w, wy) for grouped binomial. Run from
# the repo root.
suppressMessages({library(mgcv); library(jsonlite)})

args <- commandArgs(trailingOnly = TRUE)
FIX <- if (length(args)) args[1] else "tests/fixtures"

set.seed(20261217)
n <- 300
x <- round(runif(n), 4)
f <- sin(5 * x)
trials <- sample(1:6, n, TRUE)
share <- round(plogis(f + rnorm(n, sd = 0.3)), 3)

run <- function(name, family, y, weights = rep(1, n)) {
  d <- data.frame(x = x, y = y, w = weights)
  m <- suppressWarnings(gam(y ~ s(x, bs = "cr", k = 10), family = family, weights = w,
                            data = d, method = "REML"))
  list(name = name, family = m$family$family, y = y, weights = weights,
       reml = as.numeric(m$gcv.ubre))
}

counts <- rpois(n, exp(1 + f))
successes <- rbinom(n, trials, plogis(f))
cases <- list(
  run("poisson", poisson(), counts),
  run("poisson_weighted", poisson(), counts, trials / 2),
  run("binary", binomial(), as.numeric(share > 0.5)),
  run("grouped_binomial", binomial(), successes / trials, trials),
  run("shares_rounded_as_r_does", binomial(), share, trials + 0.5)
)
write_json(list(x = x, cases = cases), file.path(FIX, "reml_constants.json"),
           auto_unbox = TRUE, digits = NA)

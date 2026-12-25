#!/usr/bin/env Rscript
# gam(method = "REML") for likelihoods whose search is easy to lose: Tweedie
# with two minima in p, negative binomial on nearly Poisson counts, and Gamma
# with most responses near zero. Run from the repo root.
suppressMessages({library(mgcv); library(jsonlite)})

args <- commandArgs(trailingOnly = TRUE)
FIX <- if (length(args)) args[1] else "tests/fixtures"

tweedie <- function(seed, n, p, phi) {
  set.seed(seed)
  d <- data.frame(a = runif(n), b = runif(n))
  d$y <- rTweedie(exp(0.5 + sin(6 * d$a)), p, phi)
  list("tw", d, tw())
}
counts <- function(seed, n, theta) {
  set.seed(seed)
  d <- data.frame(a = runif(n), b = runif(n))
  d$y <- rnbinom(n, mu = exp(1 + sin(6 * d$a)), size = theta)
  list("nb", d, nb())
}
gamma <- function(family, link, seed, n, phi) {
  set.seed(seed)
  d <- data.frame(a = runif(n), b = exp(3 * rnorm(n)))
  d$y <- pmax(rgamma(n, 1 / phi, scale = exp(0.5 + sin(6 * d$a)) * phi), 1e-8)
  list(family, d, Gamma(link = link))
}

fit <- function(case) {
  d <- round(case[[2]], 10)
  m <- gam(y ~ s(a, bs = "cr", k = 8) + s(b, bs = "cr", k = 8), data = d,
           family = case[[3]], method = "REML")
  stopifnot(m$outer.info$conv == "full convergence")
  list(family = case[[1]], a = d$a, b = d$b, y = d$y, reml = as.numeric(m$gcv.ubre),
       edf = sum(m$edf), fitted = as.numeric(fitted(m)))
}
cases <- lapply(list(
  tweedie(0, 100, 1.05, 0.1), tweedie(9, 100, 1.95, 0.1),
  counts(1, 300, 1000), counts(4, 300, 100), counts(5, 300, 1000),
  gamma("gamma", "log", 7, 300, 5), gamma("Gamma", "inverse", 7, 300, 5)
), fit)
write_json(list(k = 8, cases = cases, mgcv = as.character(packageVersion("mgcv"))),
           file.path(FIX, "glm_search.json"), auto_unbox = TRUE, digits = NA)

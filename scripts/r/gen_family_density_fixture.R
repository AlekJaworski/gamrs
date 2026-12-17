#!/usr/bin/env Rscript
# Log densities of every gamrs family from R's own functions, so that each
# family's saturated log-likelihood and deviance are checked together. Run from
# the repo root.
suppressMessages({library(mgcv); library(jsonlite)})

args <- commandArgs(trailingOnly = TRUE)
FIX <- if (length(args)) args[1] else "tests/fixtures"

positive <- c(0.2, 1, 3.7)
counts <- c(0, 1, 4, 11)
mu <- c(0.3, 1.4, 6)

case <- function(family, y, mu, log_density, ...) {
  g <- expand.grid(y = y, mu = mu)
  list(family = family, parameters = list(...), y = g$y, mu = g$mu,
       log_density = log_density(g$y, g$mu))
}

# statmod's dinvgauss at dispersion phi.
log_dinvgauss <- function(y, mu, phi)
  -0.5 * log(2 * pi * phi * y^3) - (y - mu)^2 / (2 * phi * mu^2 * y)

# mgcv's ocat: thresholds -1, then each gap exp(theta).
ocat_theta <- c(0.3, -0.4)
log_ocat <- function(y, eta) {
  alpha <- c(-Inf, -1, -1 + cumsum(exp(ocat_theta)), Inf)
  log(plogis(alpha[y + 1] - eta) - plogis(alpha[y] - eta))
}

# qgam's extended log-F density at quantile tau, scale sigma, smoothing lambda.
log_elf <- function(y, mu, tau, sigma, lambda) {
  z <- (y - mu) / sigma
  (1 - tau) * z - lambda / sigma * log1p(exp(z * sigma / lambda)) -
    log(lambda) - lbeta(lambda * (1 - tau) / sigma, lambda * tau / sigma)
}

cases <- list(
  case("gaussian", c(-2, 0.5, 3), c(-1, 0, 2), function(y, m) dnorm(y, m, sqrt(0.7), log = TRUE), phi = 0.7),
  case("bernoulli", 0:1, c(0.05, 0.5, 0.9), function(y, m) dbinom(y, 1, m, log = TRUE)),
  case("poisson", counts, mu, function(y, m) dpois(y, m, log = TRUE)),
  case("gamma", positive, mu, function(y, m) dgamma(y, 1 / 0.7, scale = m * 0.7, log = TRUE), phi = 0.7),
  case("inverse_gaussian", positive, mu, function(y, m) log_dinvgauss(y, m, 0.7), phi = 0.7),
  case("negbin", counts, mu, function(y, m) dnbinom(y, size = 2.3, mu = m, log = TRUE), theta = 2.3),
  case("tweedie", c(0, positive), mu, function(y, m)
    mapply(function(y, m) ldTweedie(y, m, p = 1.4, phi = 0.7)[1], y, m), p = 1.4, phi = 0.7),
  case("tdist", c(-2, 0.5, 30), c(-1, 0, 2), function(y, m) dt((y - m) / sqrt(0.7), 4.5, log = TRUE) - log(0.7) / 2,
       nu = 4.5, sigma2 = 0.7),
  case("ocat", 1:4, c(-3, 0, 2.5), log_ocat, theta = ocat_theta),
  case("elf", c(-2, 0.5, 3), c(-1, 0, 2), function(y, m) log_elf(y, m, 0.8, 0.6, 0.2),
       tau = 0.8, sigma = 0.6, lambda = 0.2)
)
write_json(cases, file.path(FIX, "family_density.json"), auto_unbox = TRUE, digits = NA)

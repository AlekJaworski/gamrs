#!/usr/bin/env Rscript
# te() and ti() for every family that estimates its own shape parameter, and
# for the two outer searches of the families that do not. Run from the repo
# root.
suppressMessages({library(mgcv); library(jsonlite)})

args <- commandArgs(trailingOnly = TRUE)
FIX <- if (length(args)) args[1] else "tests/fixtures"

set.seed(20261217)
n <- 400
a <- round(runif(n), 4)
b <- round(runif(n), 4)
f <- sin(5 * a) + cos(4 * b) * a
y <- list(
  gaussian = f + rnorm(n, sd = 0.3),
  poisson = rpois(n, exp(1 + f)),
  bernoulli = rbinom(n, 1, plogis(2 * f)),
  scat = f + 0.3 * rt(n, 5),
  negbin = rnbinom(n, size = 3, mu = exp(1 + f)),
  tweedie = rTweedie(exp(f), 1.5, 0.5),
  ocat = as.numeric(cut(3 * f + rlogis(n), c(-Inf, -1, 1, 3, Inf)))
)
families <- list(gaussian = gaussian(), poisson = poisson(), bernoulli = binomial(),
                 scat = scat(), negbin = nb(), tweedie = tw(), ocat = ocat(R = 4))
formulas <- list(
  te = y ~ te(a, b, k = c(5, 4)),
  ti = y ~ s(a, bs = "cr", k = 6) + s(b, bs = "cr", k = 6) + ti(a, b, k = c(5, 4))
)

cases <- list()
run <- function(family, terms, method, optimizer) {
  m <- gam(formulas[[terms]], family = families[[family]], method = "REML",
           data = data.frame(a = a, b = b, y = y[[family]]), optimizer = optimizer,
           control = gam.control(epsilon = 1e-10))
  cases[[length(cases) + 1]] <<- list(
    family = family, terms = terms, method = method, n_coef = length(coef(m)),
    edf = sum(m$edf), reml = as.numeric(m$gcv.ubre), eta = as.numeric(predict(m)))
  cat(family, terms, method, "p", length(coef(m)), "edf", sum(m$edf), "reml", m$gcv.ubre, "\n")
}
for (family in names(y)) for (terms in names(formulas)) run(family, terms, "REML", c("outer", "newton"))
for (family in c("poisson", "bernoulli")) for (terms in names(formulas)) run(family, terms, "efs", "efs")

write_json(list(a = a, b = b, y = y, cases = cases),
           file.path(FIX, "tensor_families.json"), auto_unbox = TRUE, digits = NA)

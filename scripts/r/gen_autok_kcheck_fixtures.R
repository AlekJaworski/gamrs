#!/usr/bin/env Rscript
# mgcv k.check references for Gam(auto_k=True): 2-D additive cr k=10,
# bam(method = "fREML"), one fixture per family. Each records the fit's
# deviance residuals (residuals.gam's default, what k.check reads), k.check's
# table, and the basis dimensions an R GamFitter-style k loop ends on: grow a
# smooth when edf - 2 > k', by round(1.5 k'), capped at the distinct values.
#
#     Rscript scripts/r/gen_autok_kcheck_fixtures.R
suppressMessages({library(mgcv); library(jsonlite)})

FIX <- "tests/fixtures"
k <- 10L
f2 <- y ~ s(x0, k = k, bs = "cr") + s(x1, k = k, bs = "cr")

r_loop_k <- function(b, d) {
  ks <- rep(k, 2); nuniq <- c(length(unique(d$x0)), length(unique(d$x1)))
  for (it in 1:10) {
    kc <- k.check(b)
    grow <- kc[, 2] - 2 > kc[, 1]
    if (!any(grow)) break
    ks[grow] <- pmin(round(1.5 * kc[grow, 1]), nuniq[grow] - 1)
    b <- update(b, as.formula(sprintf(
      "y ~ s(x0, k = %d, bs = 'cr') + s(x1, k = %d, bs = 'cr')", ks[1], ks[2])))
  }
  ks
}

emit <- function(stem, family, d, fam, w = NULL) {
  d$w <- if (is.null(w)) 1 else w
  b <- bam(f2, data = d, method = "fREML", family = fam, weights = w)
  set.seed(1)
  kc <- k.check(b)
  n <- nrow(d)
  inputs <- list(n = n, k = rep(k, 2), family = family,
                 x_train = lapply(seq_len(n), function(i) c(d$x0[i], d$x1[i])),
                 y_train = as.numeric(d$y))
  if (!is.null(w)) inputs$weights <- as.numeric(w)
  th <- b$family$getTheta
  mgcv <- list(mu = as.numeric(fitted(b)), deviance_residuals = as.numeric(residuals(b)),
               k_prime = as.numeric(kc[, 1]), edf = as.numeric(kc[, 2]),
               k_index = as.numeric(kc[, 3]), p_value = as.numeric(kc[, 4]),
               r_loop_k = as.integer(r_loop_k(b, d)))
  if (!is.null(th)) mgcv$theta <- I(as.numeric(th(TRUE)))
  obj <- list(schema_version = 1L, name = stem,
              metadata = list(mgcv_version = as.character(packageVersion("mgcv"))),
              inputs = inputs, mgcv = mgcv)
  cat(toJSON(obj, auto_unbox = TRUE, digits = 17), file = file.path(FIX, paste0(stem, ".json")))
  cat(sprintf("  %-34s k-index %s  edf %s  loop k %s\n", stem,
              paste(round(kc[, 3], 3), collapse = ","), paste(round(kc[, 2], 2), collapse = ","),
              paste(mgcv$r_loop_k, collapse = ",")))
}

set.seed(20261204)
n <- 600
x0 <- runif(n); x1 <- runif(n)
eta <- sin(2 * pi * x0) + 0.6 * (x1 - 0.5)
mu <- exp(0.5 + 0.5 * eta)
mk <- function(y) data.frame(y = y, x0 = x0, x1 = x1)

emit("2d_autok_poisson_n600", "poisson", mk(rpois(n, mu)), poisson())
emit("2d_autok_poisson_weighted_n600", "poisson", mk(rpois(n, mu)), poisson(),
     w = runif(n, 0.5, 2))
emit("2d_autok_gamma_log_n600", "gamma", mk(rgamma(n, shape = 3, rate = 3 / mu)), Gamma(link = "log"))
emit("2d_autok_binomial_n600", "binomial", mk(rbinom(n, 1, plogis(eta))), binomial())
emit("2d_autok_nb_n600", "nb", mk(rnbinom(n, size = 2, mu = mu)), nb())
emit("2d_autok_tw_n600", "tw",
     mk(sapply(rpois(n, mu^0.5 / 0.6), function(m) if (m == 0) 0 else sum(rgamma(m, 2, 2)))), tw())
emit("2d_autok_scat_n600", "scat", mk(eta + 0.4 * rt(n, df = 4)), scat())

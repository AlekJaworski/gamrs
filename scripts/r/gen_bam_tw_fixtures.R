#!/usr/bin/env Rscript
# bam(family = tw(), method = "fREML") reference fits on synthetic Tweedie
# data with p = 1.3: one smooth, three smooths (x2 linear), and two smooths
# with prior weights; plus Tweedie(p = 1.3) (fixed p) on the three-smooth data.
# n stays under bam's chunk.size, so the basis is built from every row.
#
#     Rscript scripts/r/gen_bam_tw_fixtures.R
#
# Each fixture records the bam fit and, for comparison, gam(method = "REML"),
# which estimates p jointly with phi and lambda and so lands elsewhere. The
# one-smooth fixture also records estimate.theta at bam's fitted mean, with phi
# estimated and with phi fixed at bam's scale.
suppressMessages({library(mgcv); library(jsonlite)})

FIX <- "tests/fixtures"
k <- 10L
P_TRUE <- 1.3

summarise <- function(fit) {
  edf_term <- vapply(fit$smooth, function(s) sum(fit$edf[s$first.para:s$last.para]), 0)
  out <- list(sp = I(as.numeric(fit$sp)), scale = as.numeric(fit$sig2),
              predictions_train = as.numeric(fitted(fit)),
              linear_predictors = as.numeric(fit$linear.predictors),
              beta = as.numeric(coef(fit)), edf_per_term = I(as.numeric(edf_term)),
              edf_total = sum(fit$edf), reml = as.numeric(fit$gcv.ubre),
              iter = as.integer(fit$outer.info$iter), irls_iter = as.integer(fit$iter))
  th <- fit$family$getTheta
  if (!is.null(th)) out$theta <- I(as.numeric(th(TRUE)))
  out
}

emit <- function(path, desc, family, d, bam_fit, gam_fit, w = NULL, extra = NULL) {
  n <- nrow(d)
  xs <- grep("^x", names(d), value = TRUE)
  inputs <- list(seed = 20261203L, n = n, d = length(xs), k = I(rep(k, length(xs))),
                 bs = I(rep("cr", length(xs))), family = family, link = "log",
                 x_train = lapply(seq_len(n), function(i) I(as.numeric(d[i, xs]))),
                 y_train = as.numeric(d$y))
  if (!is.null(w)) inputs$weights <- as.numeric(w)
  name <- sub("\\.json$", "", path)
  obj <- list(schema_version = 1L, name = name, description = desc,
              metadata = list(mgcv_version = as.character(packageVersion("mgcv"))),
              inputs = inputs, bam = summarise(bam_fit), gam_reml = summarise(gam_fit))
  if (!is.null(extra)) obj <- c(obj, extra)
  cat(toJSON(obj, auto_unbox = TRUE, digits = 17), file = file.path(FIX, path))
  pb <- if (is.null(obj$bam$theta)) NA else obj$bam$theta
  pg <- if (is.null(obj$gam_reml$theta)) NA else obj$gam_reml$theta
  cat(sprintf("  %-40s bam p=%.5f phi=%.5f edf=%.3f irls %d | gam p=%.5f phi=%.5f edf=%.3f\n",
              name, pb, bam_fit$sig2, sum(bam_fit$edf), bam_fit$iter, pg, gam_fit$sig2,
              sum(gam_fit$edf)))
}

set.seed(20261203)
n <- 3000
x0 <- runif(n)
mu <- exp(0.3 + 0.9 * sin(2 * pi * x0))
d <- data.frame(y = rTweedie(mu, p = P_TRUE, phi = 1.2), x0 = x0)
f1 <- y ~ s(x0, k = k, bs = "cr")
b1 <- bam(f1, data = d, family = tw(), method = "fREML")
th_joint <- mgcv:::estimate.theta(0, tw(), d$y, fitted(b1), scale = -1, wt = rep(1, n))
th_fixed <- mgcv:::estimate.theta(0, tw(), d$y, fitted(b1), scale = b1$sig2, wt = rep(1, n))
ptrans <- function(th) { a <- 1.01; b <- 1.99; (a + b * exp(th)) / (1 + exp(th)) }
emit("1d_tw_log_bam_freml_n3000_k10_cr.json", "1-D tw(log), p estimated, bam fREML",
     "tweedie", d, b1, gam(f1, data = d, family = tw(), method = "REML"),
     extra = list(estimate_theta = list(
       mu = as.numeric(fitted(b1)), theta0 = 0, scale_fixed = b1$sig2,
       joint_theta = as.numeric(th_joint[1]), joint_log_scale = as.numeric(th_joint[2]),
       fixed_theta = as.numeric(th_fixed[1]))))
cat(sprintf("    estimate.theta: joint p=%.6f phi=%.6f | fixed-phi p=%.6f\n",
            ptrans(th_joint[1]), exp(th_joint[2]), ptrans(th_fixed[1])))

set.seed(20261204)
n <- 4000
x0 <- runif(n); x1 <- runif(n); x2 <- runif(n)
mu <- exp(0.2 + 0.8 * sin(2 * pi * x0) + 0.6 * cos(3 * x1) + 0.4 * x2)
d <- data.frame(y = rTweedie(mu, p = P_TRUE, phi = 1.5), x0 = x0, x1 = x1, x2 = x2)
f3 <- y ~ s(x0, k = k, bs = "cr") + s(x1, k = k, bs = "cr") + s(x2, k = k, bs = "cr")
emit("3d_tw_log_bam_freml_n4000_k10_cr.json", "3-D additive tw(log), p estimated, bam fREML",
     "tweedie", d, bam(f3, data = d, family = tw(), method = "fREML"),
     gam(f3, data = d, family = tw(), method = "REML"))
emit("3d_tweedie_p1.3_log_bam_freml_n4000_k10_cr.json",
     "3-D additive Tweedie(p = 1.3, log), fixed p, bam fREML", "tweedie_fixed_p", d,
     bam(f3, data = d, family = Tweedie(p = P_TRUE, link = "log"), method = "fREML"),
     gam(f3, data = d, family = Tweedie(p = P_TRUE, link = "log"), method = "REML"))

set.seed(20261205)
n <- 3000
x0 <- runif(n); x1 <- runif(n); w <- runif(n, 0.5, 2)
mu <- exp(0.5 + 0.7 * sin(2 * pi * x0) - 0.5 * (x1 - 0.5)^2 * 4)
# Prior weight w scales the dispersion: Var(y) = phi * mu^p / w.
d <- data.frame(y = rTweedie(mu, p = P_TRUE, phi = 1.0 / w), x0 = x0, x1 = x1)
f2 <- y ~ s(x0, k = k, bs = "cr") + s(x1, k = k, bs = "cr")
emit("2d_tw_log_weighted_bam_freml_n3000_k10_cr.json",
     "2-D additive tw(log), prior weights U(0.5, 2), p estimated, bam fREML", "tweedie", d,
     bam(f2, data = d, weights = w, family = tw(), method = "fREML"),
     gam(f2, data = d, weights = w, family = tw(), method = "REML"), w = w)

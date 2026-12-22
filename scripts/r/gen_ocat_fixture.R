#!/usr/bin/env Rscript
# mgcv ocat fits: 3 to 5 categories, prior weights, and a predictor whose
# effect is a straight line (its lambda runs off to infinity). Run from the
# repo root.
suppressMessages({library(mgcv); library(jsonlite)})

args <- commandArgs(trailingOnly = TRUE)
FIX <- if (length(args)) args[1] else "tests/fixtures"

set.seed(20261217)
n <- 500
a <- round(runif(n), 4)
b <- round(runif(n), 4)
w <- round(runif(n, 0.5, 2), 2)
latent <- 2 * sin(5 * a) + 1.5 * b + rlogis(n)
cut_at <- function(...) as.numeric(cut(latent, c(-Inf, ..., Inf)))
smooth_a <- ~ s(a, bs = "cr", k = 8)
smooth_ab <- ~ s(a, bs = "cr", k = 8) + s(b, bs = "cr", k = 8)

run <- function(name, formula, y, r, weights = rep(1, n)) {
  d <- data.frame(a = a, b = b, y = y, w = weights)
  m <- gam(update(formula, y ~ .), family = ocat(R = r), weights = w, data = d,
           method = "REML", control = gam.control(epsilon = 1e-10))
  stopifnot(m$outer.info$conv == "full convergence")
  list(name = name, terms = length(m$smooth), r = r, y = y, weights = weights,
       edf = sum(m$edf), reml = as.numeric(m$gcv.ubre), sp = as.numeric(m$sp),
       cut_points = m$family$getTheta(TRUE), eta = as.numeric(predict(m)),
       proba = unname(predict(m, type = "response")))
}

cases <- list(
  run("three_categories", smooth_a, cut_at(-0.5, 2), 3),
  run("four_categories", smooth_ab, cut_at(-1, 1, 3), 4),
  run("five_categories", smooth_ab, cut_at(-1, 0.2, 2, 3.5), 5),
  run("weighted", smooth_ab, cut_at(-1, 1, 3), 4, w),
  run("rare_category", smooth_ab, cut_at(-1, 4.2, 4.6), 4)
)
write_json(list(a = a, b = b, cases = cases), file.path(FIX, "ocat.json"),
           auto_unbox = TRUE, digits = NA)
for (v in cases) cat(v$name, table(v$y), "edf", v$edf, "reml", v$reml, "sp", v$sp, "cuts", v$cut_points, "\n")

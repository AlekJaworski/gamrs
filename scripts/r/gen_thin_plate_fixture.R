#!/usr/bin/env Rscript
# Parity fixture for thin-plate regression splines, mgcv's s(..., bs = "tp"):
# each case takes a different route through tprs_setup (src/tprs.c). Run from
# the repo root.
suppressMessages({library(mgcv); library(jsonlite)})

args <- commandArgs(trailingOnly = TRUE)
FIX <- if (length(args)) args[1] else "tests/fixtures"

set.seed(20261217)

wavy <- function(d) sin(5 * d$a) + cos(4 * d$b)
uniform <- function(n) {
  d <- data.frame(a = runif(n), b = runif(n, -1, 1), c = runif(n, 0, 3))
  as.data.frame(lapply(d, round, 4))
}

run <- function(name, formula, d, columns, family = gaussian(), fit = gam, method = "REML", ...) {
  new <- uniform(40)
  new[1:5, ] <- new[1:5, ] + 0.5          # outside the data
  new <- as.data.frame(lapply(new, round, 4))
  m <- fit(formula, data = d, family = family, method = method, ...)
  p <- predict(m, new, se.fit = TRUE)
  list(name = name, formula = paste(deparse(formula), collapse = ""),
       family = m$family$family, method = method, columns = columns,
       x_train = unname(as.matrix(d[columns])), y_train = d$y,
       x_new = unname(as.matrix(new[columns])),
       mgcv = list(eta = as.numeric(predict(m)), eta_new = as.numeric(p$fit),
                   se_new = as.numeric(p$se.fit), sp = as.numeric(m$sp),
                   edf = as.numeric(summary(m)$edf), reml = as.numeric(m$gcv.ubre),
                   scale = m$sig2))
}

with_y <- function(d, y) { d$y <- round(y, 5); d }
ab <- c("a", "b")

d1 <- uniform(200);  d1 <- with_y(d1, sin(6 * d1$a) + rnorm(200, sd = 0.3))
d2 <- uniform(300);  d2 <- with_y(d2, wavy(d2) + rnorm(300, sd = 0.3))
plane <- uniform(300); plane <- with_y(plane, 1 + 2 * plane$a - plane$b + rnorm(300, sd = 0.3))
d3 <- uniform(400);  d3 <- with_y(d3, wavy(d3) + d3$a * d3$c + rnorm(400, sd = 0.3))
grid <- expand.grid(a = (0:11) / 11, b = (0:8) / 4 - 1)[sample(108, 400, replace = TRUE), ]
grid <- as.data.frame(lapply(grid, round, 4)); grid$c <- 0
grid <- with_y(grid, wavy(grid) + rnorm(400, sd = 0.3))
ten <- uniform(200); ten$a <- round(ceiling(ten$a * 10) / 7, 4)
ten <- with_y(ten, sin(3 * ten$a) + rnorm(200, sd = 0.3))
big <- uniform(2300); big <- with_y(big, wavy(big) + rnorm(2300, sd = 0.3))
counts <- uniform(300); counts <- with_y(counts, rpois(300, exp(wavy(counts) / 2)))
tails <- uniform(300); tails <- with_y(tails, wavy(tails) + 0.2 * rt(300, 4))

cases <- list(
  run("1d_default_k", y ~ s(a), d1, "a"),
  run("2d", y ~ s(a, b, k = 30), d2, ab),
  run("2d_plane", y ~ s(a, b, k = 30), plane, ab),
  run("3d", y ~ s(a, b, c, k = 40), d3, c("a", "b", "c")),
  run("2d_beside_cr", y ~ s(a, b, k = 25) + s(c, bs = "cr", k = 8), d3, c("a", "b", "c")),
  run("2d_repeated_locations", y ~ s(a, b, k = 20), grid, ab),
  run("1d_k_equals_locations", y ~ s(a, k = 10), ten, "a"),
  run("1d_sampled_knots", y ~ s(a, k = 12), with_y(transform(big, a = round(a + (1:2300) * 1e-5, 5)), big$y), "a"),
  run("2d_sampled_knots", y ~ s(a, b, k = 30), big, ab),
  run("2d_poisson", y ~ s(a, b, k = 25), counts, ab, family = poisson()),
  run("2d_scat", y ~ s(a, b, k = 25), tails, ab, family = scat()),
  run("2d_select", y ~ s(a, b, k = 20) + s(c, bs = "cr", k = 8), d2, c("a", "b", "c"), select = TRUE),
  run("2d_bam", y ~ s(a, b, k = 30) + s(c, bs = "cr", k = 8), d3, c("a", "b", "c"), fit = bam, method = "fREML"),
  run("2d_bam_poisson", y ~ s(a, b, k = 25), counts, ab, family = poisson(), fit = bam, method = "fREML")
)

write_json(list(mgcv_version = as.character(packageVersion("mgcv")), cases = cases),
           file.path(FIX, "thin_plate.json"), digits = NA, auto_unbox = TRUE, matrix = "rowmajor")
for (case in cases) cat(sprintf("%-24s sp %s  edf %s  reml %.6f\n", case$name,
  paste(signif(case$mgcv$sp, 5), collapse = " "), paste(round(case$mgcv$edf, 4), collapse = " "), case$mgcv$reml))

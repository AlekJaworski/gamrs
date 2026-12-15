#!/usr/bin/env Rscript
# qgam 1.3.4 reference for a quantile with no trend in x
# (tests/qgam_calibration.rs, `qgam134_flat_trend_fits_on_the_penalty_null_space`).
#
#     QGAM_LIB=/path/to/lib-with-qgam-1.3.4 Rscript scripts/r/gen_qgam_flat_trend_fixture.R
#
# Ratios near 1 against days before a valuation date, with no time trend:
# REML sends the smooth to its linear null space (λ ~ 1e11 and up), and
# qgam's warm-started calibration pushes λ further at every σ it tries.
# Fully synthetic: restates the shape of real sale-to-list ratios without
# the real data.
lib <- Sys.getenv("QGAM_LIB")
if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
suppressMessages({library(qgam); library(jsonlite)})
VER <- as.character(packageVersion("qgam"))
stopifnot(VER == "1.3.4")

set.seed(142)
n <- 365
x <- -sort(sample(30:2050, n, replace = TRUE))
y <- 1 - abs(0.035 * rt(n, df = 3))
y[runif(n) < 0.12] <- 1
up <- runif(n) < 0.08
y[up] <- 1 + abs(rnorm(sum(up), 0, 0.05))
y <- round(pmin(pmax(y, 0.55), 1.5), 4)

k <- 30
qu <- 0.1
m <- qgam(y ~ s(x, k = k, bs = "cr"), data = data.frame(x, y), qu = qu,
          control = list(progress = FALSE))
out <- list(
  qgam_version = VER, pilot = "GCV.Cp",
  x = unname(as.matrix(x)), y = y, k = k, tau = qu,
  err = unname(m$calibr$err), log_sigma = unname(m$calibr$lsig),
  fitted = unname(m$fitted.values)
)
name <- "qgam134_1d_flat_trend_n365_q0.1_gcv"
write_json(out, file.path("tests/fixtures", paste0(name, ".json")), digits = NA, auto_unbox = TRUE)
cat(name, "err", out$err, "lsig", out$log_sigma, "\n")

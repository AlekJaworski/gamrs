#!/usr/bin/env Rscript
# qgam learning-rate calibration references for gamrs's `fit_quantile_qgam`
# (tests/qgam_calibration.rs).
#
#     Rscript scripts/r/gen_qgam_calibration_fixtures.R
#     QGAM_LIB=/path/to/lib-with-qgam-1.3.4 Rscript scripts/r/gen_qgam_calibration_fixtures.R
#
# Each case records what `qgam()` chose: the loss smoothness `err`, the
# calibrated log learning rate `lsig`, and the fitted quantile curve. Every
# case is run twice: with qgam's default pilot (mgcv's GCV.Cp) and with
# `argGam = list(method = "REML")`. qgam 2.0.0 writes `qgam_<case>[_gcv]`,
# qgam 1.3.4 (from QGAM_LIB) `qgam134_<case>[_gcv]`.
#
# Synthetic data only.
lib <- Sys.getenv("QGAM_LIB")
if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
suppressMessages({library(qgam); library(jsonlite)})
VER <- as.character(packageVersion("qgam"))
stopifnot(VER %in% c("2.0.0", "1.3.4"))
PREFIX <- if (VER == "2.0.0") "qgam_" else "qgam134_"

FIX <- "tests/fixtures"

case <- function(name, x, y, k, qu) {
  for (pilot in c("REML", "GCV.Cp")) one(name, x, y, k, qu, pilot)
}

one <- function(name, x, y, k, qu, pilot) {
  dat <- data.frame(x, y = y)
  rhs <- paste(sprintf("s(%s, k=%d, bs='cr')", colnames(x), k), collapse = " + ")
  arg <- if (pilot == "REML") list(method = "REML") else list()
  name <- paste0(PREFIX, name, if (pilot == "REML") "" else "_gcv")
  set.seed(1)
  m <- qgam(as.formula(paste("y ~", rhs)), data = dat, qu = qu,
            argGam = arg, control = list(progress = FALSE))
  out <- list(
    qgam_version = VER, pilot = pilot,
    x = unname(as.matrix(x)), y = y, k = k, tau = qu,
    err = unname(m$calibr$err), log_sigma = unname(m$calibr$lsig),
    fitted = unname(m$fitted.values)
  )
  write_json(out, file.path(FIX, paste0(name, ".json")), digits = NA, auto_unbox = TRUE)
  cat(name, "err", out$err, "lsig", out$log_sigma, "\n")
}

# 1-D, heavy-tailed noise, upper quantile.
set.seed(20261203)
n <- 400
x0 <- runif(n)
case("1d_t3_n400_q0.9", data.frame(x0 = x0),
     sin(2 * pi * x0) + 0.3 * rt(n, df = 3), k = 10, qu = 0.9)

# 2-D additive, right-skewed heteroskedastic noise, lower quantile.
set.seed(20261204)
n <- 500
x0 <- runif(n); x1 <- runif(n)
case("2d_skew_n500_q0.2", data.frame(x0 = x0, x1 = x1),
     cos(3 * x0) + 2 * (x1 - 0.5)^2 + (0.2 + 0.3 * x0) * (rgamma(n, shape = 2) - 2),
     k = 8, qu = 0.2)

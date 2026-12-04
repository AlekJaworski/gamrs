#!/usr/bin/env Rscript
# Prior-weighted quantile (ELF) references for tests/qgam_calibration.rs and tests/elf_weighted.rs.
#
#     Rscript scripts/r/gen_qgam_weighted_fixtures.R
#     QGAM_LIB=/path/to/lib-with-qgam-1.3.4 Rscript scripts/r/gen_qgam_weighted_fixtures.R
#
# qgam takes prior weights through `argGam = list(weights = w)`. Each case
# records what `qgam()` chose with them (`err`, `lsig`, the fitted curve), as
# gen_qgam_calibration_fixtures.R does, with both pilots, and `err` again with
# qgam's SHASH fit solved to convergence (`err_converged`): qgam 2.0.0 writes
# `qgam_w_<case>[_gcv]`, qgam 1.3.4 `qgam134_w_<case>[_gcv]`. With qgam 2.0.0
# it also writes `elf_w_<case>`: the weighted ELF REML fit at a fixed
# (sigma, co), `gam(..., family = elf(qu, co, theta = log(sigma)), weights = w)`
# with tight tolerances.
#
# Synthetic data only. The weights are non-uniform with a few zeros; one
# zero-weight row of the 1-D case is an outlier.
lib <- Sys.getenv("QGAM_LIB")
if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
suppressMessages({library(qgam); library(jsonlite)})
VER <- as.character(packageVersion("qgam"))
stopifnot(VER %in% c("2.0.0", "1.3.4"))
PREFIX <- if (VER == "2.0.0") "qgam_w_" else "qgam134_w_"

FIX <- "tests/fixtures"

formula_for <- function(x, k) {
  rhs <- paste(sprintf("s(%s, k=%d, bs='cr')", colnames(x), k), collapse = " + ")
  as.formula(paste("y ~", rhs))
}

write_fixture <- function(name, out) {
  write_json(out, file.path(FIX, paste0(name, ".json")), digits = NA, auto_unbox = TRUE)
}

calibrated <- function(name, x, y, w, k, qu, pilot) {
  dat <- data.frame(x, y = y)
  arg <- list(weights = w)
  if (pilot == "REML") arg$method <- "REML"
  set.seed(1)
  m <- qgam(formula_for(x, k), data = dat, qu = qu, argGam = arg,
            control = list(progress = FALSE))
  stopifnot(isTRUE(all.equal(unname(m$prior.weights), w)))
  name <- paste0(PREFIX, name, if (pilot == "REML") "" else "_gcv")
  write_fixture(name, list(
    qgam_version = VER, pilot = pilot,
    x = unname(as.matrix(x)), y = y, weights = w, k = k, tau = qu,
    err = unname(m$calibr$err), err_converged = err_converged(x, y, w, k, qu, arg),
    log_sigma = unname(m$calibr$lsig), fitted = unname(m$fitted.values)
  ))
  cat(name, "err", m$calibr$err, "lsig", m$calibr$lsig, "\n")
}

# qgam's `err` with its SHASH fit (`optim` BFGS, reltol 1.5e-8) solved to
# convergence: where the SHASH likelihood is flat, BFGS stops early enough to
# move `err` by a few 1e-4.
err_converged <- function(x, y, w, k, qu, arg) {
  g <- do.call(gam, c(list(formula_for(x, k), data = data.frame(x, y = y)), arg))
  fit_shash <- qgam:::.fitShash
  tight <- function(x) {
    f0 <- function(p) -qgam:::.llkShash(x = x, mu = p[1], tau = p[2], eps = p[3], phi = p[4])$l0
    f1 <- function(p) -qgam:::.llkShash(x = x, mu = p[1], tau = p[2], eps = p[3], phi = p[4], deriv = 1)$l1
    optim(c(mean(x), log(sd(x)), 0, 0), f0, f1, method = "BFGS",
          control = list(reltol = 1e-15, maxit = 1000))
  }
  assignInNamespace(".fitShash", tight, "qgam")
  on.exit(assignInNamespace(".fitShash", fit_shash, "qgam"))
  if (VER == "2.0.0") qgam:::.getErrParam(qu, g, g$sig2) else qgam:::.getErrParam(qu, g)
}

fixed_sigma <- function(name, x, y, w, k, qu, sigma, co) {
  dat <- data.frame(x, y = y)
  ctrl <- gam.control(epsilon = 1e-12, newton = list(conv.tol = 1e-12))
  m <- gam(formula_for(x, k), data = dat, weights = w, method = "REML",
           family = elf(qu = qu, co = co, theta = log(sigma)), control = ctrl)
  name <- paste0("elf_w_", name)
  write_fixture(name, list(
    x = unname(as.matrix(x)), y = y, weights = w, k = k, tau = qu,
    sigma = sigma, co = co, sp = unname(m$sp), fitted = unname(m$fitted.values)
  ))
  cat(name, "sp", m$sp, "converged", m$outer.info$conv, "grad", m$outer.info$grad, "\n")
}

case <- function(name, x, y, w, k, qu, sigma, co) {
  for (pilot in c("REML", "GCV.Cp")) calibrated(name, x, y, w, k, qu, pilot)
  if (VER == "2.0.0") fixed_sigma(name, x, y, w, k, qu, sigma, co)
}

# 1-D, heteroscedastic Gaussian noise, upper quantile; weights U(0.3, 2.5)
# with five zeros, one of them on an outlier.
set.seed(20261205)
n <- 400
x0 <- runif(n)
y <- sin(2 * pi * x0) + (0.2 + 0.6 * x0) * rnorm(n)
w <- runif(n, 0.3, 2.5)
zero <- sample(n, 5)
w[zero] <- 0
y[zero[1]] <- y[zero[1]] + 6
case("1d_hetero_n400_q0.8", data.frame(x0 = x0), y, w, k = 10, qu = 0.8,
     sigma = 0.08, co = 0.05)

# 2-D additive, right-skewed heteroscedastic noise, lower quantile; weights
# rising with x1, three zeros. co = sigma, as fit_quantile(sigma = s) fits.
set.seed(20261206)
n <- 500
x0 <- runif(n); x1 <- runif(n)
y <- cos(3 * x0) + 2 * (x1 - 0.5)^2 + (0.2 + 0.3 * x0) * (rgamma(n, shape = 2) - 2)
w <- exp(1.5 * (x1 - 0.5)) * runif(n, 0.5, 1.5)
w[sample(n, 3)] <- 0
case("2d_skew_n500_q0.2", data.frame(x0 = x0, x1 = x1), y, w, k = 8, qu = 0.2,
     sigma = 0.1, co = 0.1)

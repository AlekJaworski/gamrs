# Weighted quasipoisson and quasibinomial fits by REML, two cr smooths.
# Usage: Rscript scripts/r/gen_weighted_quasi_fixture.R tests/fixtures/weighted_quasi.json
suppressMessages({library(mgcv); library(jsonlite)})
set.seed(3)
n <- 600
x0 <- runif(n); x1 <- runif(n); w <- runif(n, 0.5, 2)
y <- list(quasipoisson = rpois(n, exp(sin(6 * x0) + x1^2)),
          quasibinomial = as.numeric(runif(n) < plogis(2 * (sin(6 * x0) + sin(3 * x1)) - 1)))
cases <- lapply(names(y), function(fam) {
  d <- data.frame(x0 = x0, x1 = x1, y = y[[fam]], w = w)
  m <- gam(y ~ s(x0, bs = "cr", k = 10) + s(x1, bs = "cr", k = 10),
           family = get(fam)(), weights = w, data = d, method = "REML")
  list(family = fam, edf = sum(m$edf), rho = as.numeric(log(m$sp)),
       scale = m$scale, eta = as.numeric(predict(m)), conv = m$outer.info$conv)
})
write_json(list(x0 = x0, x1 = x1, w = w, y = y, cases = cases,
                mgcv_version = as.character(packageVersion("mgcv"))),
           commandArgs(TRUE)[1], digits = NA, auto_unbox = TRUE)

# Paper 3 Lee-type bounds for log earnings replacement among the re-employed
# (preregistration/p3_worker_race.md, section 11; econometrics_standards.md, selection).
#
# Uses Semenova's basic_lee_bound (github.com/vsemenova/leebounds, commit 8c79595, downloaded at
# run time to data/interim/p3/leebounds; no licence, analysis only) within cells of pre-determined
# covariates, with the direction of selection free in each cell (conditional monotonicity on a
# discrete X), aggregated by always-taker mass P(x) * min(s0, s1). Treatment: top vs bottom
# exposure tercile; selection: employed at survey; outcome: log replacement. Run per period
# (pre / post 2022 losses); the change is [L_post - U_pre, U_post - L_pre]. Confidence regions:
# a cluster bootstrap over lost occupations (the same draw for both periods), then Semenova's
# compute_confidence_region. Her general routines are not used: they drop weights in the first
# stage and stop on one failed draw.
# Usage: Rscript R/p3_leebounds.R <lee.parquet> <out.json> [draws=999]
suppressPackageStartupMessages({
  library(arrow); library(jsonlite); library(dplyr); library(expm); library(reldist)
})
args <- commandArgs(trailingOnly = TRUE)
draws <- if (length(args) >= 3) as.integer(args[3]) else 999L
LB <- Sys.glob("data/interim/p3/leebounds/leebounds-*")[1]
source(file.path(LB, "R/auxiliary.R")); source(file.path(LB, "R/leebounds.R"))

d <- as.data.frame(read_parquet(args[1]))
d$outcome[d$selection == 0] <- 0

cell_lee <- function(df) {
  res <- lapply(split(df, df$cell, drop = TRUE), function(c) {
    if (length(unique(c$treat)) < 2 || sum(c$selection[c$treat == 1]) < 2 ||
        sum(c$selection[c$treat == 0]) < 2) return(NULL)
    b <- tryCatch(basic_lee_bound(c[, c("treat", "selection", "outcome", "weights")],
                                  treat_helps = NULL), error = function(e) NULL)
    if (is.null(b) || is.na(b$lower_bound) || is.na(b$upper_bound)) return(NULL)
    data.frame(lb = b$lower_bound, ub = b$upper_bound,
               m = sum(c$weights) * min(b$s0, b$s1), w = sum(c$weights))
  })
  r <- bind_rows(res)
  list(lower = weighted.mean(r$lb, r$m), upper = weighted.mean(r$ub, r$m),
       mass_used = sum(r$w) / sum(df$weights))
}

both <- function(dat) {
  a <- cell_lee(dat[dat$post == 0, ]); b <- cell_lee(dat[dat$post == 1, ])
  c(pre_l = a$lower, pre_u = a$upper, post_l = b$lower, post_u = b$upper,
    diff_l = b$lower - a$upper, diff_u = b$upper - a$lower,
    pre_mass = a$mass_used, post_mass = b$mass_used)
}

est <- both(d)
occs <- unique(d$occ)
idx <- split(seq_len(nrow(d)), d$occ)
B <- t(sapply(seq_len(draws), function(b) {
  set.seed(20261024 + b)
  dr <- sample(occs, replace = TRUE)
  r <- tryCatch(both(d[unlist(idx[as.character(dr)]), ]), error = function(e) rep(NA_real_, 8))
  r
}))
ok <- stats::complete.cases(B)
region <- function(cols) {
  ci <- compute_confidence_region(B[ok, cols], est[cols], 0.05)
  as.numeric(ci)
}
out <- list(estimate = as.list(est), draws = draws, draws_ok = sum(ok),
            ci95_pre = region(1:2), ci95_post = region(3:4), ci95_diff = region(5:6),
            cells = length(unique(d$cell)))
write_json(out, args[2], auto_unbox = TRUE, digits = NA, pretty = TRUE)

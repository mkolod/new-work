# Paper 2, deviation 5 / post-freeze item P4 (docs/decisions.md, 2026-11-11): Rambachan-Roth
# relative-magnitude intervals with the joint covariance of the pre and post coefficients
# (honest_fit.json), HonestDiD 0.2.8, createSensitivityResults_relativeMagnitudes, default method,
# numPrePeriods = 1, numPostPeriods = 1, Mbar 0.5, 1, 2, alpha 0.05 and 0.10. Normalisation as
# registered: the 2009 coefficient (two five-year steps before 2019) divided by 2; sensitivity: unscaled.
# Usage (repository root): Rscript papers/p2_new_work/analysis/postfreeze/honest_rm.R
.libPaths(c("/home/marek/ai-labor-program/renv/library/linux-ubuntu-noble/R-4.6/aarch64-unknown-linux-gnu", .libPaths()))
suppressPackageStartupMessages({library(HonestDiD); library(jsonlite)})
here <- "papers/p2_new_work/analysis/postfreeze"
fits <- fromJSON(file.path(here, "honest_fit.json"), simplifyVector = FALSE)$fits
out <- list(label = "deviation 5 (post-freeze); HonestDiD relative magnitudes with the joint covariance",
            honestdid_version = as.character(packageVersion("HonestDiD")), results = list())
for (f in fits) {
  b <- c(f$b2009, f$b2024)
  V <- matrix(unlist(f$V), 2, 2, byrow = TRUE)
  for (norm in c("five_year_step", "unscaled")) {
    s <- if (norm == "five_year_step") c(0.5, 1) else c(1, 1)
    bh <- b * s
    Sg <- diag(s) %*% V %*% diag(s)
    for (a in c(0.05, 0.10)) {
      r <- createSensitivityResults_relativeMagnitudes(betahat = bh, sigma = Sg, numPrePeriods = 1,
                                                       numPostPeriods = 1, Mbarvec = c(0.5, 1, 2),
                                                       alpha = a)
      orig <- constructOriginalCS(betahat = bh, sigma = Sg, numPrePeriods = 1, numPostPeriods = 1,
                                  alpha = a)
      out$results[[length(out$results) + 1]] <- list(
        matcher = f$matcher, normalisation = norm, alpha = a, betahat = bh, sigma = Sg,
        original = list(lb = orig$lb, ub = orig$ub),
        rm = lapply(seq_len(nrow(r)), function(i) list(Mbar = r$Mbar[i], lb = r$lb[i], ub = r$ub[i],
                                                        method = as.character(r$method[i]))))
    }
  }
}
write_json(out, file.path(here, "honest_rm.json"), auto_unbox = TRUE, digits = 10, pretty = TRUE)
cat("wrote honest_rm.json\n")

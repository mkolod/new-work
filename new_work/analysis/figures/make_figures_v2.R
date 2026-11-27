# Paper 2 v2 figures (post-freeze presentation; docs/decisions.md 2026-11-11; docs/figure_style.md).
# Draws the tidy CSVs written by v2_data.py and the v1 tidy CSVs; no estimation. No title lines: the
# manuscript captions carry titles and numbering.
# Usage (repository root): Rscript papers/p2_new_work/analysis/figures/make_figures_v2.R
.libPaths(c("/home/marek/ai-labor-program/renv/library/linux-ubuntu-noble/R-4.6/aarch64-unknown-linux-gnu", .libPaths()))
source("R/figures/theme_ailabor.R")
dd <- "papers/p2_new_work/figures/v2/data"
v1 <- "papers/p2_new_work/analysis/figures/data_deviation3"
out <- "papers/p2_new_work/figures/v2"
rd <- function(d, f) utils::read.csv(file.path(d, f), check.names = FALSE, encoding = "UTF-8")
OI <- AIL_OKABE_ITO
ink_mix <- function(mode, w) ail_mix(ail_mode(mode)$ink, ail_mode(mode)$paper, w)
YEAR_COL <- c("2009" = OI[["skyblue"]], "2019" = OI[["blue"]], "2024" = OI[["vermillion"]])

# ---- unmatched title responses by exposure (deviation 3) ---------------------------------------
f1p <- rd(v1, "fig1_points.csv"); f1b <- rd(v1, "fig1_bands.csv")
f1p$year <- as.character(f1p$year); f1b$year <- as.character(f1b$year)
fig_rate <- function(mode) {
  p <- ggplot()
  for (y in names(YEAR_COL)) {
    b <- f1b[f1b$year == y, ]
    if (!nrow(b)) next
    p <- p + ail_bands(b, YEAR_COL[[y]], mode, median = unique(data.frame(x = b$x, y = b$fit)))
  }
  p + geom_point(data = f1p, aes(E, rate, colour = year), size = 1.6) +
    scale_colour_manual(values = vapply(YEAR_COL, ail_col, "", mode = mode)) +
    facet_wrap(~year, nrow = 1) +
    labs(x = "Occupation exposure E (standardised across occupations)",
         y = "Unmatched responses per 1,000 write-ins",
         colour = "Sample year (dots, own fit; thin lines repeat other years' fits)") +
    theme_ailabor(mode) + theme(legend.position = "bottom")
}

# ---- every preregistered estimate, both runs ---------------------------------------------------
es <- rd(dd, "estimates.csv")
ORDER <- c("Unmatched-response gradient, per sd", "New minus existing tasks (θ)", "Software unmatched responses",
           "Broad software-linked group: jobs", "Broad software-linked group: real pay")
es$yn <- match(es$name, ORDER)
es$y <- -es$yn + ifelse(es$run == "Frozen run (internally frozen plan; record)", -0.18, 0.18)
es$y[es$name == ORDER[2]] <- -2
RUNCOL <- c("Corrected matcher (deviation 3)" = OI[["blue"]], "Frozen run (internally frozen plan; record)" = OI[["vermillion"]])
fig_est <- function(mode) {
  p <- ggplot() + ail_margin(1, mode, axis = "x")
  for (r in names(RUNCOL)) {
    d <- es[es$run == r, ]
    lv <- if (all(is.na(d$lower_0.5))) c(0.9, 0.95) else c(0.5, 0.9, 0.95)
    p <- p + ail_pointintervals(d, RUNCOL[[r]], mode, x = "y", horizontal = TRUE)
  }
  lab <- data.frame(y = -seq_along(ORDER), name = ORDER)
  p + scale_y_continuous(breaks = lab$y, labels = lab$name, expand = expansion(add = 0.5)) +
    annotate("text", x = 3.2, y = -0.45, label = "blue: corrected matcher (deviation 3)", hjust = 0,
             size = 8, size.unit = "pt", family = ail_font(), colour = ail_col(OI[["blue"]], mode)) +
    annotate("text", x = 3.2, y = -0.8, label = "vermillion: frozen run (record)", hjust = 0,
             size = 8, size.unit = "pt", family = ail_font(), colour = ail_col(OI[["vermillion"]], mode)) +
    labs(x = "Estimate in units of its margin Δ (grey: −Δ to +Δ)", y = NULL) +
    theme_ailabor(mode) + theme(panel.grid.major.y = element_blank())
}

# ---- the 33 occupation gaps and theta ----------------------------------------------------------
g <- rd(dd, "gaps.csv"); th <- rd(dd, "theta.csv")
g <- g[order(g$gap, g$new_tasks), ]
shorten <- function(x, n = 30) ifelse(nchar(x) > n, paste0(substr(x, 1, n - 1), "…"), x)
g$occ_title <- shorten(g$occ_title)
g$y <- seq_len(nrow(g))
th$y <- nrow(g) + 2
fig_gap <- function(mode, plain = FALSE) {
  labs_y <- c(g$occ_title, if (plain) "Average over new tasks" else "θ, average over new tasks (inferential)")
  ggplot() + ail_margin(0.10, mode, axis = "x") +
    geom_point(data = g, aes(gap, y, size = new_tasks), colour = ail_col(OI[["blue"]], mode), alpha = 0.9) +
    ail_pointintervals(transform(th, estimate = theta), OI[["vermillion"]], mode, x = "y", horizontal = TRUE) +
    scale_size_area(max_size = 3.2, breaks = c(1, 3, 6), name = "New tasks") +
    scale_y_continuous(breaks = c(g$y, th$y), labels = labs_y, expand = expansion(add = 0.8)) +
    scale_x_continuous(limits = c(-0.3, 0.42)) +
    labs(x = if (plain) "AI-exposure rating, new minus older tasks"
             else "Rated exposure, new minus comparators", y = NULL) +
    theme_ailabor(mode) + theme(panel.grid.major.y = element_blank(), legend.position = "bottom",
                                axis.text.y = element_text(size = 8))
}

# ---- the software estimates against their placebo groups (no projection line) -------------------
pl <- rd(dd, "placebo.csv"); mk <- rd(dd, "placebo_marks.csv")
PAN <- c(H3 = "Software unmatched responses (placebo sets of three occupations)",
         H4a = "Broad software-linked group: jobs (placebo triples)",
         H4b = "Broad software-linked group: real mean wage (placebo triples)")
pl$panel <- factor(PAN[pl$panel], levels = PAN); mk$panel <- factor(PAN[mk$panel], levels = PAN)
fig_placebo <- function(mode) {
  ggplot(pl, aes(beta)) +
    geom_histogram(bins = 40, fill = ink_mix(mode, 0.35), colour = NA) +
    geom_vline(data = mk, aes(xintercept = value), colour = ail_col(OI[["vermillion"]], mode), linewidth = 0.9) +
    facet_wrap(~panel, ncol = 1, scales = "free") +
    labs(x = "Group coefficient (log points)", y = "Placebo groups") + theme_ailabor(mode)
}

# ---- exposure measures and placebo treatments (new-title gradient) -----------------------------
ms <- rd(dd, "measures.csv")
ms$y <- factor(ms$measure, levels = rev(ms$measure))
fig_meas <- function(mode) {
  ggplot() + ail_margin(1, mode, axis = "x") +
    ail_pointintervals(ms, OI[["blue"]], mode, x = "y", horizontal = TRUE) +
    labs(x = "Unmatched-response gradient in units of Δ = log 1.25 (grey: −Δ to +Δ)", y = NULL) +
    theme_ailabor(mode) + theme(panel.grid.major.y = element_blank())
}

# ---- popsci: the gradient change in percent, both matchers --------------------------------------
pg <- rd(dd, "popsci_gradient.csv")
pg$y <- factor(pg$run, levels = rev(pg$run))
fig_pop1 <- function(mode) {
  m <- ail_mode(mode)
  ggplot() +
    geom_vline(xintercept = 0, colour = ail_mix(m$ink, m$paper, 0.5), linewidth = 0.3) +
    ail_pointintervals(pg, OI[["blue"]], mode, x = "y", horizontal = TRUE, levels = c(0.9, 0.95)) +
    scale_x_continuous(limits = c(-5, 5)) + scale_y_discrete(expand = expansion(add = c(0.6, 0.6))) +
    labs(x = "Relative change in the share of unmatched title answers per step of AI exposure, 2019 to 2024 (%)", y = NULL) +
    theme_ailabor(mode) + theme(panel.grid.major.y = element_blank())
}

# popsci figure 2: the task contrast only (aggregate interval)
fig_pop2 <- function(mode) {
  m <- ail_mode(mode)
  d <- transform(th, y = "Newly recorded minus older tasks", estimate = theta)
  ggplot() +
    geom_vline(xintercept = 0, colour = ail_mix(m$ink, m$paper, 0.5), linewidth = 0.3) +
    ail_pointintervals(d, OI[["vermillion"]], mode, x = "y", horizontal = TRUE, levels = c(0.9, 0.95)) +
    scale_x_continuous(limits = c(-0.2, 0.25)) +
    labs(x = "Difference in rated AI exposure (0-1 rating scale)", y = NULL) +
    theme_ailabor(mode) + theme(panel.grid.major.y = element_blank())
}

# frozen-run rate figure, redrawn without embedded annotations (supplement)
v1f <- "papers/p2_new_work/analysis/figures/data_frozen"
f1pf <- rd(v1f, "fig1_points.csv"); f1bf <- rd(v1f, "fig1_bands.csv")
f1pf$year <- as.character(f1pf$year); f1bf$year <- as.character(f1bf$year)
fig_rate_frozen <- function(mode) {
  p <- ggplot()
  for (y in names(YEAR_COL)) {
    b <- f1bf[f1bf$year == y, ]
    if (!nrow(b)) next
    p <- p + ail_bands(b, YEAR_COL[[y]], mode, median = unique(data.frame(x = b$x, y = b$fit)))
  }
  p + geom_point(data = f1pf, aes(E, rate, colour = year), size = 1.6) +
    scale_colour_manual(values = vapply(YEAR_COL, ail_col, "", mode = mode)) +
    facet_wrap(~year, nrow = 1) +
    labs(x = "Occupation exposure E (standardised across occupations)",
         y = "Unmatched responses per 1,000 write-ins", colour = "Sample year") +
    theme_ailabor(mode) + theme(legend.position = "bottom")
}

# software industries, redrawn without embedded annotations (supplement)
f5o <- rd(v1, "fig5_observed.csv"); f5p <- rd(v1, "fig5_paths.csv")
qdate <- function(q) as.Date(paste0(substr(q, 1, 4), "-", sprintf("%02d", (as.integer(substr(q, 6, 6)) - 1) * 3 + 2), "-15"))
f5o$date <- qdate(f5o$quarter); f5p$date <- qdate(f5p$quarter)
SER5 <- c("5415" = "NAICS 5415 computer systems design", "54_excl_5415" = "NAICS 54 excluding 5415",
          "software_publishers" = "Software publishers (not spliced)", "data_processing_518" = "Data processing, 518 (not spliced)")
f5o$panel <- factor(SER5[f5o$series], levels = SER5); f5p$panel <- factor(SER5[f5p$series], levels = SER5)
f5o$grp <- paste(f5o$series, f5o$segment)
fig_ind <- function(mode) {
  p <- ggplot() + ail_recessions(mode, from = "2010-01-01")
  for (br in c("trend-stationary", "random walk")) {
    b <- f5p[f5p$branch == br, ]
    col <- if (br == "trend-stationary") OI[["blue"]] else OI[["green"]]
    if (br == "trend-stationary") p <- p + ail_bands(transform(b, x = date), col, mode)
    p <- p + geom_line(data = unique(b[, c("date", "fit", "panel", "series")]), aes(date, fit, group = series),
                       colour = ail_col(col, mode), linewidth = ail_lw(0.9), linetype = if (br == "random walk") "22" else "solid")
  }
  p + geom_line(data = f5o, aes(date, log_emp, group = grp), colour = ail_mode(mode)$ink, linewidth = ail_lw(0.9)) +
    facet_wrap(~panel, ncol = 2, scales = "free_y") + labs(x = NULL, y = "log employment") + theme_ailabor(mode)
}

# ---- v9 main Figure 1: the two primary outcomes, each on its own scale (docs/decisions.md 2026-11-16) ----
pn <- rd(dd, "primary_native.csv")
PNL <- c(H1 = "Unmatched-response gradient (log points per sd; grey ±log 1.25)",
         H2 = "Newly recorded minus comparator tasks, θ (0–1 score; grey ±0.10)")
pn$panel <- factor(PNL[pn$hyp], levels = PNL)
pn$y <- ifelse(pn$hyp == "H2", "Model ratings", ifelse(grepl("^Frozen", pn$run), "Frozen run (record)", "Corrected matcher"))
pn$y <- factor(pn$y, levels = rev(c("Corrected matcher", "Frozen run (record)", "Model ratings")))
mg <- data.frame(panel = factor(PNL, levels = PNL), d = c(log(1.25), 0.10))
fig_primary <- function(mode) {
  m <- ail_mode(mode)
  p <- ggplot() +
    geom_rect(data = mg, aes(xmin = -d, xmax = d, ymin = -Inf, ymax = Inf), fill = ail_mix(m$ink, m$paper, 0.09), inherit.aes = FALSE) +
    geom_vline(xintercept = 0, colour = ail_mix(m$ink, m$paper, 0.5), linewidth = 0.3)
  for (r in unique(pn$run)) {
    d <- pn[pn$run == r, ]
    col <- if (grepl("^Frozen", r)) OI[["vermillion"]] else OI[["blue"]]
    p <- p + ail_pointintervals(d, col, mode, x = "y", horizontal = TRUE)
  }
  p + facet_wrap(~panel, ncol = 1, scales = "free") + labs(x = NULL, y = NULL) +
    theme_ailabor(mode) + theme(panel.grid.major.y = element_blank())
}

# ---- v9 popsci Figure 1: unmatched shares before and after the matching correction -------------------
ps <- rd(dd, "popsci_shares.csv")
ps$matching <- factor(ps$matching, levels = rev(c("Original matching", "Corrected matching")))
ps$year <- as.character(ps$year)
fig_pop_shares <- function(mode) {
  ggplot(ps, aes(share, matching, fill = year)) +
    geom_col(position = position_dodge(width = 0.75), width = 0.7) +
    geom_text(aes(label = paste0(year, ": ", round(share), "%")), position = position_dodge(width = 0.75),
              hjust = -0.08, size = 10, size.unit = "pt", family = ail_font(), colour = ail_mode(mode)$ink) +
    scale_fill_manual(values = vapply(YEAR_COL[c("2019", "2024")], ail_col, "", mode = mode), guide = "none") +
    scale_x_continuous(limits = c(0, 100), expand = expansion(mult = c(0, 0.02))) +
    labs(x = "Share of sampled write-in titles that matched no title in the Census index (%)", y = NULL) +
    theme_ailabor(mode, base_size = 11) + theme(panel.grid.major.y = element_blank())
}

# ---- v9 popsci Figure 2: what the 59 newly recorded tasks turned out to be --------------------------------
pt9 <- rd(dd, "popsci_tasks.csv")
pt9$group <- c("Returned: listed for the same occupation in an earlier release (30)", "Near-copy of a task listed for another occupation, excluding the 30 (13)", "Related wording only, no near-copy (16)")
pt9$group <- factor(pt9$group, levels = rev(pt9$group))
fig_pop_tasks <- function(mode) {
  ggplot(pt9, aes(n, group)) + geom_col(fill = ail_col(OI[["vermillion"]], mode), width = 0.6) +
    geom_text(aes(label = n), hjust = -0.3, size = 10, size.unit = "pt", family = ail_font(), colour = ail_mode(mode)$ink) +
    scale_x_continuous(limits = c(0, 34), expand = expansion(mult = c(0, 0.02))) +
    scale_y_discrete(labels = function(x) vapply(strwrap(x, 30, simplify = FALSE), paste, "", collapse = "\n")) +
    labs(x = "Task records selected as new (59 in all)", y = NULL) +
    theme_ailabor(mode, base_size = 11) + theme(panel.grid.major.y = element_blank())
}

ail_save(fig_rate, "p2_unmatched_rate", out, height = 3.3)
ail_save(fig_est, "p2_estimates_v2", out, height = 3.4)
ail_save(function(mode) fig_gap(mode), "p2_task_gaps", out, height = 6.6)
ail_save(function(mode) fig_gap(mode, plain = TRUE), "popsci_task_gaps", out, height = 6.2)
ail_save(fig_placebo, "p2_software_placebo_v2", out, height = 4.8)
ail_save(fig_meas, "p2_measures_v2", out, height = 3.2)
ail_save(fig_pop1, "popsci_gradient", out, height = 1.8)
ail_save(fig_pop2, "popsci_theta", out, height = 1.3)
ail_save(fig_rate_frozen, "p2_unmatched_rate_frozen", out, height = 3.3)
ail_save(fig_ind, "p2_software_industries_v2", out, height = 4.6)
ail_save(fig_primary, "p2_primary_v9", out, height = 2.6)
ail_save(fig_pop_shares, "popsci_shares_v9", out, height = 1.9)
ail_save(fig_pop_tasks, "popsci_tasks_v9", out, height = 1.9)

# ---- v10 main Figure 1: the diagnostics first (matcher ladder, task funnel, restorations) ----------------------
dl <- rd(dd, "diag_ladder.csv"); dl$step <- factor(dl$step, levels = rev(unique(dl$step[order(dl$order)]))); dl$year <- as.character(dl$year)
df <- rd(dd, "diag_funnel.csv"); df$stage <- factor(df$stage, levels = rev(df$stage[order(df$order)]))
fig_diag <- function(mode) {
  a <- ggplot(dl, aes(share, step, colour = year)) + geom_point(size = 2.2) +
    scale_colour_manual(values = vapply(YEAR_COL[c("2019", "2024")], ail_col, "", mode = mode), name = NULL) +
    scale_x_continuous(limits = c(45, 80)) +
    labs(x = "Unmatched write-ins (%), rules added in order", y = NULL, title = "A. Title matcher") +
    theme_ailabor(mode) + theme(legend.position = "bottom", panel.grid.major.y = element_blank())
  b <- ggplot(df, aes(n, stage)) + geom_segment(aes(x = 10, xend = n, yend = stage), colour = ail_col(OI[["blue"]], mode), linewidth = 4.2) +
    geom_text(aes(label = format(n, big.mark = ",")), hjust = -0.15, size = 8, size.unit = "pt", family = ail_font(), colour = ail_mode(mode)$ink) +
    scale_x_log10(limits = c(10, 40000)) +
    labs(x = "O*NET task statements (log scale)", y = NULL, title = "B. Task selection") +
    theme_ailabor(mode) + theme(panel.grid.major.y = element_blank())
  c <- ggplot(pt9, aes(n, group)) + geom_col(fill = ail_col(OI[["vermillion"]], mode), width = 0.6) +
    geom_text(aes(label = n), hjust = -0.3, size = 8, size.unit = "pt", family = ail_font(), colour = ail_mode(mode)$ink) +
    scale_x_continuous(limits = c(0, 34)) +
    scale_y_discrete(labels = function(x) vapply(strwrap(x, 34, simplify = FALSE), paste, "", collapse = "\n")) +
    labs(x = "Selected task records (59)", y = NULL, title = "C. Prior records, releases 20.1–31.0") +
    theme_ailabor(mode) + theme(panel.grid.major.y = element_blank())
  patchwork::wrap_plots(a, b, c, ncol = 1, heights = c(1.1, 1, 0.9))
}
ail_save(fig_diag, "p2_diagnostics_v10", out, height = 6.4)
ail_save(fig_pop_shares, "popsci_shares_v9", out, height = 2.0)
ail_save(fig_pop_tasks, "popsci_tasks_v9", out, height = 2.3)
# v10: the exposure comparisons, current evidence only (the frozen matcher's row moves to provenance)
fig_primary10 <- function(mode) {
  keep <- pn[!grepl("^Frozen", pn$run), ]
  keep$y <- factor(ifelse(keep$hyp == "H2", "Model ratings", "Corrected matcher"))
  m <- ail_mode(mode)
  p <- ggplot() + geom_rect(data = mg, aes(xmin = -d, xmax = d, ymin = -Inf, ymax = Inf), fill = ail_mix(m$ink, m$paper, 0.05), inherit.aes = FALSE) +
    geom_vline(xintercept = 0, colour = ail_mix(m$ink, m$paper, 0.5), linewidth = 0.3)
  p + ail_pointintervals(keep, OI[["blue"]], mode, x = "y", horizontal = TRUE) +
    facet_wrap(~panel, ncol = 1, scales = "free") + labs(x = NULL, y = NULL) +
    theme_ailabor(mode) + theme(panel.grid.major.y = element_blank())
}
ail_save(fig_primary10, "p2_primary_v10", out, height = 2.2)

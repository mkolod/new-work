# Paper 2 figures (preregistration/p2_new_work.md section 14; docs/figure_style.md). Presentation
# only: draws the tidy CSVs that ailabor.analysis.p2_figures writes. Before the tag they come from
# SIMULATED results only (p2_figures.simulated_results); every title then says so. Usage:
#   Rscript papers/p2_new_work/analysis/figures/make_figures.R <data_dir> <out_dir>
# Margins (section 2; config/p2_prereg.yaml margins): H1 and H3 log 1.25, H2 0.10, H4a 0.05,
# H4b 0.03, S5 5% of employment.
source("R/figures/theme_ailabor.R")
suppressPackageStartupMessages(library(patchwork))

args <- commandArgs(trailingOnly = TRUE)
data_dir <- if (length(args) >= 1) args[1] else "papers/p2_new_work/figures/data"
out <- if (length(args) >= 2) args[2] else "papers/p2_new_work/figures"
rd <- function(f) utils::read.csv(file.path(data_dir, f), check.names = FALSE, encoding = "UTF-8")
OI <- AIL_OKABE_ITO
cap <- function(...) paste(c(...), collapse = "\n")
ink_mix <- function(mode, w) ail_mix(ail_mode(mode)$ink, ail_mode(mode)$paper, w)
src <- rd("fig3_estimates.csv")$source[1]
tag <- function(t) if (identical(src, "SIMULATED")) paste0("SIMULATED DATA: ", t) else t
txt8 <- function(mode, w = 0.75) list(size = 8, size.unit = "pt", family = ail_font(),
                                      colour = ink_mix(mode, w))
YEAR_COL <- c("2009" = OI[["skyblue"]], "2019" = OI[["blue"]], "2024" = OI[["vermillion"]])

# ---- 1. new-title rate by exposure ------------------------------------------------------------
f1p <- rd("fig1_points.csv"); f1b <- rd("fig1_bands.csv")
f1p$year <- as.character(f1p$year); f1b$year <- as.character(f1b$year)
fig1 <- function(mode) {
  p <- ggplot()
  for (y in names(YEAR_COL)) {
    b <- f1b[f1b$year == y, ]
    if (!nrow(b)) next
    p <- p + ail_bands(b, YEAR_COL[[y]], mode,
                       median = unique(data.frame(x = b$x, y = b$fit)))
  }
  p + geom_point(data = f1p, aes(E, rate, colour = year), size = 1.6) +
    scale_colour_manual(values = vapply(YEAR_COL, ail_col, "", mode = mode)) +
    facet_wrap(~year, nrow = 1) +
    labs(title = tag("Paper 2, figure 1: new-title rate by AI exposure"),
         x = "Exposure E (standardised, employment-weighted)",
         y = "New titles per 1,000 write-ins",
         caption = cap("Dots: 20 equal-count bins of occupations (pooled counts). Lines: Poisson fit of new titles on E",
                       "with offset log write-ins, one sample at a time; bands 50/90/95% (HC1). H1's estimate is the",
                       "change in this slope (figure 3); 2009 counts are allocated to 2018 codes (mean draw).")) +
    theme_ailabor(mode) + theme(legend.position = "none")
}

# ---- 2. exposure of new vs existing tasks -----------------------------------------------------
f2 <- rd("fig2_gaps.csv")
fig2 <- function(mode) {
  th <- f2[1, ]
  th$x <- "θ (H2)"
  f2$x <- paste0("occupations, ", f2$window, " window")
  ggplot() + ail_margin(th$delta, mode, axis = "y") +
    geom_dotplot(data = f2, aes(x = x, y = q), binaxis = "y", stackdir = "center",
                 binwidth = 0.04, dotsize = 0.9, fill = ail_col(OI[["blue"]], mode),
                 colour = NA) +
    ail_pointintervals(th, OI[["vermillion"]], mode, x = "x", estimate = "theta") +
    labs(title = tag("Paper 2, figure 2: exposure of new tasks minus their comparators"),
         x = NULL, y = "Rated exposure, new − comparators (beta scale)",
         caption = cap(sprintf("Dots: 50 quantiles of the within-occupation gap (%d occupations; each dot 2%%).", th$n_occ),
                       "Right: θ, H2's within-occupation gap, with 50/90/95% intervals (CR3).",
                       sprintf("Grey: ±Δ = %.2f (preregistered).", th$delta))) +
    theme_ailabor(mode)
}

# ---- 3. all H estimates -----------------------------------------------------------------------
f3 <- rd("fig3_estimates.csv")
f3$panel <- factor(ifelse(f3$panel == "confirmatory", "Confirmatory (Holm over H1, H2)",
                          "Secondary (no power at their margins)"),
                   levels = c("Confirmatory (Holm over H1, H2)", "Secondary (no power at their margins)"))
f3$y <- factor(f3$hyp, levels = rev(c("H1", "H2", "H3", "H4a", "H4b")))
fig3 <- function(mode) {
  rng <- range(c(f3$lower_0.95, f3$upper_0.95, -1, 1), na.rm = TRUE)
  lab <- f3; lab$xl <- rng[2] + 0.08 * diff(rng)
  lab$txt <- sprintf("%s  (%.3f)", lab$label, lab$estimate_raw)
  ggplot() + ail_margin(1, mode, axis = "x") +
    ail_pointintervals(f3, OI[["blue"]], mode, x = "y", horizontal = TRUE) +
    geom_text(data = lab, aes(x = xl, y = y, label = txt), hjust = 0, size = 8, size.unit = "pt",
              family = ail_font(), colour = ink_mix(mode, 0.75)) +
    facet_wrap(~panel, ncol = 1, scales = "free_y") +
    scale_x_continuous(expand = expansion(mult = c(0.02, 0.55))) +
    labs(title = tag("Paper 2, figure 3: every hypothesis, in units of its margin"),
         x = "Estimate / Δ (grey: the margin ±Δ)", y = NULL,
         caption = cap("Bars: 50/90/95% intervals (H1 CR1, H2 CR3; H3 and H4 randomisation intervals, 90/95% only).",
                       "Right: the preregistered label and the raw estimate. H3 and H4 compare one group with placebo groups",
                       "and can detect only changes several times their margins: an inconclusive result is their expected outcome.")) +
    theme_ailabor(mode) + theme(panel.grid.major.y = element_blank())
}

# ---- 4. software group against its placebo distribution ---------------------------------------
f4 <- rd("fig4_placebo.csv"); f4m <- rd("fig4_marks.csv")
PANEL4 <- c(H3 = "H3: new titles (placebo sets)", H4a = "H4a: employment (placebo triples)",
            H4b = "H4b: real mean wage (placebo triples)")
f4$panel <- factor(PANEL4[f4$panel], levels = PANEL4); f4m$panel <- factor(PANEL4[f4m$panel], levels = PANEL4)
fig4 <- function(mode) {
  sw <- f4m[f4m$kind == "software", ]; bls <- f4m[f4m$kind == "bls_projection_pace", ]
  ggplot(f4, aes(beta)) +
    geom_histogram(bins = 40, fill = ink_mix(mode, 0.35), colour = NA) +
    geom_vline(data = sw, aes(xintercept = value), colour = ail_col(OI[["vermillion"]], mode),
               linewidth = 0.9) +
    geom_vline(data = bls, aes(xintercept = value), colour = ink_mix(mode, 0.6),
               linewidth = 0.4, linetype = "22") +
    facet_wrap(~panel, ncol = 1, scales = "free") +
    labs(title = tag("Paper 2, figure 4: the software group against its placebo groups"),
         x = "Group coefficient (log points)", y = "Placebo groups",
         caption = cap("Grey: placebo coefficients; vermillion: the software group's. H4a dashed line, descriptive only: the BLS",
                       "2023–33 projection pace for software developers (1,692.1 to 1,995.7 thousand, Machovec, Rieley and Rolen",
                       "2025) times six years; a projection, not a counterfactual, and not on β₄'s scale of a deviation.")) +
    theme_ailabor(mode)
}

# ---- 5. software industries (S5) --------------------------------------------------------------
f5o <- rd("fig5_observed.csv"); f5p <- rd("fig5_paths.csv")
qdate <- function(q) as.Date(paste0(substr(q, 1, 4), "-", sprintf("%02d", (as.integer(substr(q, 6, 6)) - 1) * 3 + 2), "-15"))
f5o$date <- qdate(f5o$quarter); f5p$date <- qdate(f5p$quarter)
SER5 <- c("5415" = "5415 computer systems design (S5 series)",
          "54_excl_5415" = "NAICS 54 excluding 5415 (comparison)",
          "software_publishers" = "Software publishers 5112 | 513210 (not spliced)",
          "data_processing_518" = "518 data processing, pre | post 2022 (not spliced)")
f5o$panel <- factor(SER5[f5o$series], levels = SER5); f5p$panel <- factor(SER5[f5p$series], levels = SER5)
f5o$grp <- paste(f5o$series, f5o$segment)
fig5 <- function(mode) {
  p <- ggplot() + ail_recessions(mode, from = "2010-01-01")
  for (br in c("random walk", "trend-stationary")) {
    b <- f5p[f5p$branch == br, ]
    col <- if (br == "trend-stationary") OI[["blue"]] else OI[["green"]]
    for (s in unique(b$series)) {
      bs <- b[b$series == s, ]
      if (br == "trend-stationary") {
        p <- p + ail_bands(transform(bs, x = date), col, mode)
      }
      p <- p + geom_line(data = unique(bs[, c("date", "fit", "panel")]), aes(date, fit),
                         colour = ail_col(col, mode), linewidth = ail_lw(0.9),
                         linetype = if (br == "random walk") "22" else "solid")
    }
  }
  p + geom_line(data = f5o, aes(date, log_emp, group = grp), colour = ail_mode(mode)$ink,
                linewidth = ail_lw(0.9)) +
    facet_wrap(~panel, ncol = 2, scales = "free_y") +
    labs(title = tag("Paper 2, figure 5: software industries, quarterly log employment (QCEW, NSA)"),
         x = NULL, y = "log employment",
         caption = cap("Ink: observed (private, mean of monthly levels). Blue, with 50/90/95% bands: trend-stationary extrapolation",
                       "from 2015Q1–2019Q4; green dashed: random walk with drift from the same window. Both pretest branches are",
                       "shown, neither is a headline; the deviations of record (2023Q1 on) are in the S5 table. Shaded: NBER recessions.")) +
    theme_ailabor(mode)
}

# ---- 6. who works there (S7) ------------------------------------------------------------------
f6 <- rd("fig6_composition.csv")
f6s <- f6[f6$variable != "employment", ]
f6s$y <- factor(paste(f6s$variable, f6s$category, sep = ": "),
                levels = rev(unique(paste(f6s$variable, f6s$category, sep = ": "))))
GRP6 <- c(software = "Software group (PUMS 1010, 1021, 1022)", top_tercile = "Top exposure tercile")
f6s$panel <- factor(GRP6[f6s$group], levels = GRP6)
fig6 <- function(mode) {
  a <- f6s[f6s$year == "2019", ]; b <- f6s[f6s$year == "2024", ]
  ggplot() +
    ail_pointintervals(a, OI[["blue"]], mode, x = "y", horizontal = TRUE, levels = c(0.95), point_size = 1.2) +
    ail_pointintervals(b, OI[["vermillion"]], mode, x = "y", horizontal = TRUE, levels = c(0.95), point_size = 1.2) +
    facet_wrap(~panel, nrow = 1) +
    labs(title = tag("Paper 2, figure 6: who works there, 2019 (blue) and 2024 (vermillion)"),
         x = "Share of the group's employed workers", y = NULL,
         caption = cap("ACS PUMS, person weights; 95% intervals from the 80 successive-difference replicate weights.",
                       "Composition, not a causal effect by group. Age bins outside 22–64 are 'other'.")) +
    theme_ailabor(mode) + theme(panel.grid.major.y = element_blank(),
                                axis.text.y = element_text(size = 8))
}

# ---- 7. exposure-measure comparison -----------------------------------------------------------
f7 <- rd("fig7_measures.csv")
f7$y <- factor(paste(f7$hyp, f7$measure, sep = ": "), levels = rev(paste(f7$hyp, f7$measure, sep = ": ")))
fig7 <- function(mode) {
  ggplot() + ail_margin(1, mode, axis = "x") +
    ail_pointintervals(f7, OI[["blue"]], mode, x = "y", horizontal = TRUE) +
    labs(title = tag("Paper 2, figure 7: H1 and H2 under every exposure measure"),
         x = "Estimate / Δ (grey: the margin ±Δ)", y = NULL,
         caption = cap("50/90/95% intervals. The primary measure is Eloundou et al.'s human beta; the others are those of section 5.")) +
    theme_ailabor(mode) + theme(panel.grid.major.y = element_blank())
}

ail_save(fig1, "p2_new_title_rate", out, height = 3.6)
ail_save(fig2, "p2_task_exposure_gap", out, height = 3.8)
ail_save(fig3, "p2_estimates", out, height = 4.2)
ail_save(fig4, "p2_software_placebo", out, height = 5.2)
ail_save(fig5, "p2_software_industries", out, height = 5.2)
ail_save(fig6, "p2_who_works_there", out, height = 6.5)
ail_save(fig7, "p2_exposure_measures", out, height = 3.4)

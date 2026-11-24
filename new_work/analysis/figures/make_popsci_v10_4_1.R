# Paper 2 pop-sci v10.4.1 figure: the title-matcher ladder (main Figure 1A) with plain row labels and axis,
# for the author's plain-language draft. Draws the stored tidy CSV figures/v2/data/diag_ladder.csv; no
# estimation. (The task-records figure reuses popsci_tasks_v9 from make_figures_v2.R unchanged.)
# Usage (repository root): Rscript papers/p2_new_work/analysis/figures/make_popsci_v10_4_1.R
.libPaths(c("/home/marek/ai-labor-program/renv/library/linux-ubuntu-noble/R-4.6/aarch64-unknown-linux-gnu", .libPaths()))
source("R/figures/theme_ailabor.R")
dd <- "papers/p2_new_work/figures/v2/data"
out <- "papers/p2_new_work/figures/v2"
OI <- AIL_OKABE_ITO
YEAR_COL <- c("2019" = OI[["blue"]], "2024" = OI[["vermillion"]])

dl <- utils::read.csv(file.path(dd, "diag_ladder.csv"), check.names = FALSE, encoding = "UTF-8")
PLAIN <- c("Original matcher" = "Original search",
           "+ See-references" = "+ cross-references",
           "+ backslash qualifiers" = "+ text after a backslash",
           "+ education qualifiers" = "+ education qualifiers",
           "+ word order (corrected)" = "+ reversed word order")
stopifnot(all(dl$step %in% names(PLAIN)))
dl$step <- unname(PLAIN[dl$step])
dl$step <- factor(dl$step, levels = rev(unique(dl$step[order(dl$order)])))
dl$year <- as.character(dl$year)

fig_pop_ladder <- function(mode) {
  ggplot(dl, aes(share, step, colour = year)) + geom_point(size = 2.6) +
    scale_colour_manual(values = vapply(YEAR_COL, ail_col, "", mode = mode), name = NULL) +
    scale_x_continuous(limits = c(45, 80), breaks = c(50, 60, 70, 80), labels = function(x) paste0(x, "%")) +
    labs(x = "Share of write-in job titles the search could not match", y = NULL) +
    theme_ailabor(mode, base_size = 11) +
    theme(legend.position = "bottom", panel.grid.major.y = element_blank())
}
ail_save(fig_pop_ladder, "popsci_ladder_v10_4_1", out, height = 2.1)

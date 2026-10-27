# Program-wide figure house style (docs/figure_style.md, author decision 2026-10-27).
# Every figure in every paper is drawn here, in ggplot2 4.x; Python analyses write tidy files
# (CSV/Parquet of estimates, quantiles, draws) and an R figure script reads them and calls these
# helpers. Use:
#   source("R/figures/theme_ailabor.R")
#   build <- function(mode) ggplot(...) + ail_bands(..., mode = mode) + theme_ailabor(mode)
#   ail_save(build, "p1_fan", "papers/p1/figures")
# A figure is a *builder*, a function of mode ("light" or "dark"), because band shades, the
# recession and margin greys and the categorical "black" are pre-mixed against the paper colour
# of each mode (no alpha anywhere in the house layers).
suppressPackageStartupMessages({
  library(ggplot2)
  library(jsonlite)
})

AIL_FONT <- "Source Sans 3"           # SIL OFL 1.1, user-level install, docs/uninstall.md
AIL_FALLBACK_FONT <- "Liberation Sans"
AIL_MIN_TEXT_PT <- 8                  # smallest text at final (print) size
AIL_WIDTH_IN <- 6.5                   # default final width (one text column of a paper)
AIL_HEIGHT_IN <- 4
AIL_PNG_PX <- 1600                    # PNG width in pixels (6.5 in at ~246 dpi)

# Light and dark modes: ggplot2 4 complete-theme ink/paper.
AIL_MODES <- list(
  light = list(ink = "#1B1B1B", paper = "#FFFFFF"),
  dark  = list(ink = "#E6E6E6", paper = "#15181C")
)

# Okabe & Ito (2008); hex values as in grDevices::palette.colors(palette = "Okabe-Ito").
# Yellow (#F0E442) is left out: too little contrast on white. "black" is the mode's ink.
AIL_OKABE_ITO <- c(
  blue = "#0072B2", vermillion = "#D55E00", green = "#009E73", purple = "#CC79A7",
  orange = "#E69F00", skyblue = "#56B4E9", black = "#000000"
)

# Weight of the line colour in the opaque pre-mixed band fills (rest is paper).
AIL_BAND_WEIGHTS <- c("0.5" = 0.55, "0.9" = 0.32, "0.95" = 0.16)
# On a dark paper the same weights look too faint, so the dark mode uses heavier mixes.
AIL_BAND_WEIGHTS_DARK <- c("0.5" = 0.62, "0.9" = 0.40, "0.95" = 0.24)
# Intervals (point-interval plots) are thin lines, so they need more ink: graded by both
# thickness (pt) and shade.
AIL_INTERVAL_WEIGHTS <- c("0.5" = 1.00, "0.9" = 0.70, "0.95" = 0.45)
AIL_INTERVAL_WIDTHS <- c("0.5" = 3.2, "0.9" = 1.6, "0.95" = 0.7)

# NBER US business-cycle peaks and troughs (months), from
# https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions (read 2026-10-27).
AIL_NBER_RECESSIONS <- data.frame(
  peak = as.Date(c("1945-02-01", "1948-11-01", "1953-07-01", "1957-08-01", "1960-04-01",
                   "1969-12-01", "1973-11-01", "1980-01-01", "1981-07-01", "1990-07-01",
                   "2001-03-01", "2007-12-01", "2020-02-01")),
  trough = as.Date(c("1945-10-01", "1949-10-01", "1954-05-01", "1958-04-01", "1961-02-01",
                     "1970-11-01", "1975-03-01", "1980-07-01", "1982-11-01", "1991-03-01",
                     "2001-11-01", "2009-06-01", "2020-04-01"))
)

ail_font <- function() {
  fams <- tryCatch(systemfonts::system_fonts()$family, error = function(e) character())
  if (AIL_FONT %in% fams) return(AIL_FONT)
  warning("Source Sans 3 not installed (see docs/uninstall.md); falling back to ",
          AIL_FALLBACK_FONT, call. = FALSE)
  AIL_FALLBACK_FONT
}

ail_mode <- function(mode = c("light", "dark")) AIL_MODES[[match.arg(mode)]]

# Opaque mix of colour `col` with `with` in sRGB: weight w of col, 1 - w of `with`.
ail_mix <- function(col, with, w) {
  n <- max(length(col), length(with), length(w))
  a <- grDevices::col2rgb(rep_len(col, n)) / 255
  b <- grDevices::col2rgb(rep_len(with, n)) / 255
  w <- rep(rep_len(unname(w), n), each = 3)
  m <- a * w + b * (1 - w)
  grDevices::rgb(m[1, ], m[2, ], m[3, ])
}

# A data colour in the given mode. Okabe-Ito hues are dark-ish for a dark paper, so the dark mode
# lifts every data colour 25% toward white (same hue, readable on #15181C). House helpers call
# this themselves; call it for colours you pass to plain ggplot2 layers.
AIL_DARK_LIFT <- 0.25
ail_col <- function(col, mode = "light") {
  if (match.arg(mode, c("light", "dark")) == "light") return(col)
  ail_mix(col, "#FFFFFF", 1 - AIL_DARK_LIFT)
}

# Categorical colours for n series (Okabe-Ito without yellow); "black" becomes the mode's ink.
ail_palette <- function(n = NULL, mode = "light") {
  pal <- stats::setNames(ail_col(AIL_OKABE_ITO, mode), names(AIL_OKABE_ITO))
  pal["black"] <- ail_mode(mode)$ink
  if (is.null(n)) return(pal)
  if (n > length(pal)) stop("more than ", length(pal), " categories: use small multiples instead")
  unname(pal[seq_len(n)])
}

scale_colour_ail <- function(mode = "light", ...) {
  ggplot2::discrete_scale("colour", palette = function(n) ail_palette(n, mode), ...)
}
scale_fill_ail <- function(mode = "light", ...) {
  ggplot2::discrete_scale("fill", palette = function(n) ail_palette(n, mode), ...)
}
# Sequential: viridis (default) or cividis (colour-vision-deficiency optimised).
scale_colour_ail_seq <- function(option = "viridis", ...) ggplot2::scale_colour_viridis_c(option = option, end = 0.92, ...)
scale_fill_ail_seq <- function(option = "viridis", ...) ggplot2::scale_fill_viridis_c(option = option, end = 0.92, ...)

# Band fills for a line colour: named by level ("0.5", "0.9", "0.95").
ail_band_shades <- function(col, mode = "light", levels = c(0.5, 0.9, 0.95)) {
  key <- format_level(levels)
  if (!all(key %in% names(AIL_BAND_WEIGHTS))) stop("band levels must be among 0.5, 0.9, 0.95")
  w <- if (mode == "dark") AIL_BAND_WEIGHTS_DARK else AIL_BAND_WEIGHTS
  stats::setNames(ail_mix(ail_col(col, mode), ail_mode(mode)$paper, w[key]), key)
}

format_level <- function(x) as.character(as.numeric(x))

# Line width in pt -> ggplot2 linewidth units (lwd 1 = 1/96 in; linewidth 1 = .pt lwd).
ail_lw <- function(pt) pt * 96 / 72.27 / ggplot2::.pt

theme_ailabor <- function(mode = "light", base_size = 9, base_family = ail_font()) {
  m <- ail_mode(mode)
  grid_col <- ail_mix(m$ink, m$paper, 0.12)
  small <- ggplot2::rel(AIL_MIN_TEXT_PT / base_size)
  ggplot2::theme_minimal(base_size = base_size, base_family = base_family,
                         ink = m$ink, paper = m$paper, accent = AIL_OKABE_ITO[["blue"]]) +
    ggplot2::theme(
      plot.background = ggplot2::element_rect(fill = m$paper, colour = NA),
      panel.grid.minor = ggplot2::element_blank(),
      panel.grid.major = ggplot2::element_line(colour = grid_col, linewidth = 0.3),
      axis.ticks = ggplot2::element_line(colour = grid_col, linewidth = 0.3),
      axis.text = ggplot2::element_text(size = small, colour = ail_mix(m$ink, m$paper, 0.75)),
      axis.title = ggplot2::element_text(size = ggplot2::rel(1)),
      plot.title = ggplot2::element_text(size = ggplot2::rel(1.15), face = "bold"),
      plot.title.position = "plot",
      plot.subtitle = ggplot2::element_text(size = ggplot2::rel(1)),
      plot.caption = ggplot2::element_text(size = small, hjust = 0,
                                           colour = ail_mix(m$ink, m$paper, 0.75)),
      plot.caption.position = "plot",
      strip.text = ggplot2::element_text(size = ggplot2::rel(1), face = "bold", hjust = 0),
      legend.text = ggplot2::element_text(size = small),
      legend.title = ggplot2::element_text(size = small),
      legend.position = "none",                        # direct labels over legends
      plot.margin = ggplot2::margin(6, 6, 6, 6)
    )
}

# Nested 50/90/95% bands (opaque, outermost first) and the median line.
# `data`: tidy quantile table with columns x, level, lower, upper (one row per x and level);
# `median`: data frame with x and y (optional). One series per call; call again per series.
ail_bands <- function(data, colour = AIL_OKABE_ITO[["blue"]], mode = "light", median = NULL,
                      x = "x", lower = "lower", upper = "upper", level = "level",
                      line_pt = 0.9) {
  if (is.null(data) || !nrow(data)) {
    data <- NULL
  } else {
    data$.lvl <- format_level(data[[level]])
  }
  layers <- if (is.null(data)) list() else ail_band_layers(data, colour, mode, x, lower, upper)
  if (!is.null(median)) {
    layers <- c(layers, list(ggplot2::geom_line(
      data = median, mapping = ggplot2::aes(x = .data$x, y = .data$y),
      colour = ail_col(colour, mode), linewidth = ail_lw(line_pt), inherit.aes = FALSE
    )))
  }
  layers
}

ail_band_layers <- function(data, colour, mode, x, lower, upper) {
  shades <- ail_band_shades(colour, mode, unique(as.numeric(data$.lvl)))
  lv <- names(sort(stats::setNames(as.numeric(names(shades)), names(shades)), decreasing = TRUE))
  lapply(lv, function(k) {
    ggplot2::geom_ribbon(
      data = data[data$.lvl == k, ],
      mapping = ggplot2::aes(x = .data[[x]], ymin = .data[[lower]], ymax = .data[[upper]]),
      fill = shades[[k]], colour = NA, inherit.aes = FALSE
    )
  })
}

# Point estimates with graded 50/90/95% intervals (thickness and shade), vertical by default.
# `data`: columns x, estimate, and lower_<lvl>/upper_<lvl> for each level, e.g. lower_0.9.
ail_pointintervals <- function(data, colour = AIL_OKABE_ITO[["blue"]], mode = "light",
                               x = "x", estimate = "estimate", levels = c(0.5, 0.9, 0.95),
                               horizontal = FALSE, point_size = 1.8) {
  paper <- ail_mode(mode)$paper
  colour <- ail_col(colour, mode)
  keys <- format_level(sort(levels, decreasing = TRUE))
  layers <- lapply(keys, function(k) {
    col <- ail_mix(colour, paper, AIL_INTERVAL_WEIGHTS[[k]])
    lw <- ail_lw(AIL_INTERVAL_WIDTHS[[k]])
    lo <- paste0("lower_", k); hi <- paste0("upper_", k)
    if (horizontal) {
      ggplot2::geom_linerange(data = data, ggplot2::aes(y = .data[[x]], xmin = .data[[lo]], xmax = .data[[hi]]),
                              colour = col, linewidth = lw, inherit.aes = FALSE)
    } else {
      ggplot2::geom_linerange(data = data, ggplot2::aes(x = .data[[x]], ymin = .data[[lo]], ymax = .data[[hi]]),
                              colour = col, linewidth = lw, inherit.aes = FALSE)
    }
  })
  pt <- if (horizontal) ggplot2::aes(y = .data[[x]], x = .data[[estimate]]) else ggplot2::aes(x = .data[[x]], y = .data[[estimate]])
  c(layers, list(ggplot2::geom_point(data = data, mapping = pt, shape = 21, size = point_size,
                                     fill = paper, colour = colour, stroke = 0.9, inherit.aes = FALSE)))
}

# NBER recessions as light grey rectangles behind the data (add before the data layers).
ail_recessions <- function(mode = "light", from = NULL, to = NULL, dates = AIL_NBER_RECESSIONS) {
  m <- ail_mode(mode)
  d <- dates
  if (!is.null(from)) d <- d[d$trough >= as.Date(from), ]
  if (!is.null(to)) d <- d[d$peak <= as.Date(to), ]
  ggplot2::geom_rect(data = d, ggplot2::aes(xmin = .data$peak, xmax = .data$trough, ymin = -Inf, ymax = Inf),
                     fill = ail_mix(m$ink, m$paper, 0.10), colour = NA, inherit.aes = FALSE)
}

# Economic-significance margin [-delta, delta] shaded, with the zero line (add first).
ail_margin <- function(delta, mode = "light", axis = c("y", "x")) {
  axis <- match.arg(axis)
  m <- ail_mode(mode)
  fill <- ail_mix(m$ink, m$paper, 0.09)
  zero <- ail_mix(m$ink, m$paper, 0.5)
  if (axis == "y") {
    list(ggplot2::annotate("rect", xmin = -Inf, xmax = Inf, ymin = -delta, ymax = delta, fill = fill),
         ggplot2::geom_hline(yintercept = 0, colour = zero, linewidth = 0.3))
  } else {
    list(ggplot2::annotate("rect", ymin = -Inf, ymax = Inf, xmin = -delta, xmax = delta, fill = fill),
         ggplot2::geom_vline(xintercept = 0, colour = zero, linewidth = 0.3))
  }
}

# Direct labels at the right end of each series (instead of a legend). `data` has x, y, label
# and colour columns (one row per series, usually the last point); widen the right margin.
ail_end_labels <- function(data, size_pt = 9, nudge = 0) {
  list(
    ggplot2::geom_text(data = data, ggplot2::aes(x = .data$x, y = .data$y, label = .data$label),
                       colour = data$colour, hjust = 0, nudge_x = nudge, size = size_pt,
                       size.unit = "pt", family = ail_font(), inherit.aes = FALSE),
    ggplot2::coord_cartesian(clip = "off")
  )
}

# ---- saving ---------------------------------------------------------------------------------

# The ggplots inside a figure: the plot itself, or every panel of a patchwork.
ail_components <- function(p) {
  if (inherits(p, "patchwork")) {
    lapply(seq_along(p), function(i) p[[i]])
  } else {
    list(p)
  }
}

# Marks per layer: rows of the built layer data (points, path vertices, rectangles, dots).
ail_count_marks <- function(p) {
  b <- ggplot2::ggplot_build(p)
  vapply(b$data, nrow, integer(1))
}

# Text sizes in pt: theme text elements and text layers. Returns the smallest found.
ail_min_text_pt <- function(p) {
  th <- ggplot2::complete_theme(p$theme)
  els <- c("axis.text.x", "axis.text.y", "axis.title.x", "axis.title.y", "plot.title",
           "plot.subtitle", "plot.caption", "strip.text.x", "strip.text.y", "legend.text",
           "legend.title")
  sizes <- vapply(els, function(e) {
    el <- ggplot2::calc_element(e, th)
    if (inherits(el, "element_text") && !inherits(el, "element_blank") && !is.null(el$size)) el$size else NA_real_
  }, numeric(1))
  b <- ggplot2::ggplot_build(p)
  for (i in seq_along(p$layers)) {
    g <- p$layers[[i]]$geom
    if (inherits(g, c("GeomText", "GeomLabel")) && "size" %in% names(b$data[[i]])) {
      unit <- p$layers[[i]]$geom_params$size.unit %||% "mm"
      s <- b$data[[i]]$size * switch(unit, pt = 1, mm = ggplot2::.pt, cm = 10 * ggplot2::.pt,
                                     `in` = 72.27, pc = 12, 1)
      sizes <- c(sizes, min(s))
    }
  }
  min(sizes, na.rm = TRUE)
}

# Poppler render time at 150 dpi, a proxy for a PDF viewer drawing the page. The minimum of
# `reps` runs, because single sub-second timings on the shared box vary several-fold.
ail_render_seconds <- function(pdf, dpi = 150, reps = 3) {
  if (!nzchar(Sys.which("pdftoppm"))) return(NA_real_)
  out <- tempfile()
  t <- vapply(seq_len(reps), function(i) {
    unname(system.time(system2("pdftoppm", c("-r", dpi, "-png", shQuote(pdf), shQuote(out)),
                               stdout = FALSE, stderr = FALSE))[["elapsed"]])
  }, numeric(1))
  unlink(Sys.glob(paste0(out, "*")))
  min(t)
}

ail_write_pdf <- function(p, path, width, height) {
  ggplot2::ggsave(path, p, device = grDevices::cairo_pdf, width = width, height = height,
                  units = "in", bg = p$theme$plot.background$fill %||% "white")
}

ail_write_png <- function(p, path, width, height, px, mode) {
  dpi <- px / width
  ggplot2::ggsave(path, p, device = ragg::agg_png, width = width, height = height, units = "in",
                  dpi = dpi, bg = ail_mode(mode)$paper)
}

# Write <name>.pdf (cairo_pdf, embedded font), <name>-light.png, <name>-dark.png and
# <name>.json (which path the vector/raster rule took and why) into `dir`.
# Rule (docs/figure_style.md): vector by default; hybrid (rasterise only the dense layer(s) at
# raster_dpi, text and axes stay vector) if one layer has > max_marks marks, or the vector PDF
# exceeds max_pdf_bytes, or poppler renders it at 150 dpi in more than max_render_s seconds.
ail_save <- function(build, name, dir, width = AIL_WIDTH_IN, height = AIL_HEIGHT_IN,
                     png_px = AIL_PNG_PX, max_marks = 20000, max_pdf_bytes = 1e6,
                     max_render_s = 0.5, raster_dpi = 600, min_text_pt = AIL_MIN_TEXT_PT) {
  if (inherits(build, "ggplot")) {
    stop("ail_save() needs a builder function(mode) so the dark variant can re-mix its shades")
  }
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  p <- build("light")
  parts <- ail_components(p)
  smallest <- min(vapply(parts, ail_min_text_pt, numeric(1)))
  if (smallest < min_text_pt - 1e-6) {
    stop(sprintf("%s: text at %.1f pt is below the %g pt minimum", name, smallest, min_text_pt))
  }
  marks <- unlist(lapply(parts, ail_count_marks))
  pdf <- file.path(dir, paste0(name, ".pdf"))
  ail_write_pdf(p, pdf, width, height)
  vec_bytes <- file.size(pdf)
  vec_render <- ail_render_seconds(pdf)
  reasons <- character()
  if (any(marks > max_marks)) reasons <- c(reasons, sprintf("layer marks %d > %d", max(marks), max_marks))
  if (vec_bytes > max_pdf_bytes) reasons <- c(reasons, sprintf("pdf %d bytes > %d", vec_bytes, max_pdf_bytes))
  if (!is.na(vec_render) && vec_render > max_render_s) {
    reasons <- c(reasons, sprintf("render %.2f s > %.2f s at 150 dpi", vec_render, max_render_s))
  }
  rasterised <- integer()
  path <- "vector"
  final_bytes <- vec_bytes
  final_render <- vec_render
  if (length(reasons) && length(parts) > 1) {
    stop(name, ": hybrid rule triggered in a multi-panel figure (", paste(reasons, collapse = "; "),
         "); wrap the dense layer in ggrastr::rasterise(dpi = ", raster_dpi, ") in the builder")
  }
  if (length(reasons)) {
    rasterised <- which(marks > max_marks)
    if (!length(rasterised)) rasterised <- which.max(marks)
    for (i in rasterised) p$layers[[i]] <- ggrastr::rasterise(p$layers[[i]], dpi = raster_dpi, dev = "ragg")
    ail_write_pdf(p, pdf, width, height)
    final_bytes <- file.size(pdf)
    final_render <- ail_render_seconds(pdf)
    path <- "hybrid"
  }
  pngs <- list()
  for (mode in c("light", "dark")) {
    f <- file.path(dir, sprintf("%s-%s.png", name, mode))
    ail_write_png(build(mode), f, width, height, png_px, mode)
    pngs[[mode]] <- basename(f)
  }
  side <- list(
    figure = name, path = path, reasons = I(reasons),
    marks_per_layer = as.list(stats::setNames(marks, paste0("layer", seq_along(marks)))),
    rasterised_layers = as.list(rasterised), raster_dpi = if (length(rasterised)) raster_dpi else NULL,
    vector_pdf_bytes = vec_bytes, vector_render_s = round(vec_render, 3),
    final_pdf_bytes = final_bytes, final_render_s = round(final_render, 3),
    thresholds = list(max_marks = max_marks, max_pdf_bytes = max_pdf_bytes, max_render_s = max_render_s),
    width_in = width, height_in = height, png_px = png_px, min_text_pt = round(smallest, 2),
    font = ail_font(), files = list(pdf = basename(pdf), png_light = pngs$light, png_dark = pngs$dark),
    versions = list(R = as.character(getRversion()), ggplot2 = as.character(utils::packageVersion("ggplot2")),
                    ggdist = as.character(utils::packageVersion("ggdist")),
                    ggrastr = as.character(utils::packageVersion("ggrastr")))
  )
  jsonlite::write_json(side, file.path(dir, paste0(name, ".json")), auto_unbox = TRUE,
                       pretty = TRUE, null = "null")
  invisible(side)
}

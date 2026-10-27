"""Python side of the figure house style (docs/figure_style.md).

Python analyses never draw paper figures. They write tidy files (CSV/Parquet of estimates,
quantiles, draws) and hand them to an R figure script that sources R/figures/theme_ailabor.R.
`draw()` runs that script with Rscript from the repo root (so the renv library is active);
`quantize_png()` shrinks the committed PNG companions (256-colour palette, no dithering), which
roughly halves their size with no visible change for flat-colour charts.

CLI: python -m ailabor.utils.figures quantize docs/figure_examples/*.png
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def draw(script: str | Path, *args: str | Path, timeout: int = 600) -> None:
    """Run an R figure script (path relative to the repo root) on tidy input files."""
    r = subprocess.run(["Rscript", str(script), *map(str, args)], cwd=ROOT,
                       capture_output=True, text=True, timeout=timeout, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"{script} failed:\n{r.stderr[-3000:]}")


def quantize_png(path: str | Path, colors: int = 256) -> tuple[int, int]:
    """Rewrite a PNG as a palette image; returns (bytes before, bytes after).

    Records the step in the figure's sidecar JSON (<name>.json next to <name>-light.png).
    """
    from PIL import Image

    path = Path(path)
    before = path.stat().st_size
    with Image.open(path) as im:
        q = im.convert("RGB").quantize(colors=colors, method=Image.Quantize.MEDIANCUT,
                                       dither=Image.Dither.NONE)
    q.save(path, optimize=True)
    after = path.stat().st_size
    stem = path.stem.rsplit("-", 1)[0]
    side = path.with_name(f"{stem}.json")
    if side.exists():
        meta = json.loads(side.read_text())
        meta.setdefault("png_quantized", {})[path.name] = {"colors": colors, "bytes_before": before,
                                                          "bytes_after": after}
        side.write_text(json.dumps(meta, indent=2) + "\n")
    return before, after


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "quantize":
        sys.exit("usage: python -m ailabor.utils.figures quantize <png> [<png> ...]")
    for f in sys.argv[2:]:
        b, a = quantize_png(f)
        print(f"{f}: {b / 1024:.0f} KB -> {a / 1024:.0f} KB")

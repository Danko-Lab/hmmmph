"""Pure-vector SVG renderers for CWM sequence logos, per-motif histograms, and metaplots."""

from __future__ import annotations

import base64
import html as _html
from functools import lru_cache

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

from hmmmph.metaplot import MotifMetaplot

_ALPHABET = "ACGT"
_COLORS = {"A": "#109648", "C": "#255C99", "G": "#F7B32B", "T": "#D62839"}
_FONT = FontProperties(weight="bold")


def _unit_glyph_path(glyph: str, ref_glyph: str = "E") -> MplPath:
    """Return a unit-height, width-normalized Matplotlib Path for *glyph*."""
    path_orig = TextPath((0, 0), glyph, size=1, prop=_FONT)
    dims = path_orig.get_extents()
    ref_dims = TextPath((0, 0), ref_glyph, size=1, prop=_FONT).get_extents()
    ref_width = max(dims.width, ref_dims.width)
    stretch = (
        Affine2D()
        .translate(tx=-dims.x0, ty=-dims.y0)
        .scale(sx=1.0 / ref_width, sy=1.0 / dims.height)
        .translate(tx=(1.0 - dims.width / ref_width) / 2.0, ty=0.0)
    )
    return stretch.transform_path(path_orig)


def _mpl_path_to_svg_d(path: MplPath) -> str:
    """Convert a unit-normalized Matplotlib Path (y-up) to an SVG path ``d`` string (y-down)."""
    parts: list[str] = []
    for verts, code in path.iter_segments(simplify=False):
        if code == MplPath.MOVETO:
            parts.append(f"M{verts[0]:.3f} {1.0 - verts[1]:.3f}")
        elif code == MplPath.LINETO:
            parts.append(f"L{verts[0]:.3f} {1.0 - verts[1]:.3f}")
        elif code == MplPath.CURVE3:
            parts.append(
                f"Q{verts[0]:.3f} {1.0 - verts[1]:.3f} {verts[2]:.3f} {1.0 - verts[3]:.3f}"
            )
        elif code == MplPath.CURVE4:
            parts.append(
                f"C{verts[0]:.3f} {1.0 - verts[1]:.3f} "
                f"{verts[2]:.3f} {1.0 - verts[3]:.3f} "
                f"{verts[4]:.3f} {1.0 - verts[5]:.3f}"
            )
        elif code == MplPath.CLOSEPOLY:
            parts.append("Z")
    return "".join(parts)


@lru_cache(maxsize=1)
def _svg_glyph_paths() -> dict[str, str]:
    """Build and cache normalized SVG path strings for A, C, G, T once per process."""
    return {glyph: _mpl_path_to_svg_d(_unit_glyph_path(glyph)) for glyph in _ALPHABET}


def _trim_cwm(cwm: np.ndarray, trim_frac: float = 0.08) -> np.ndarray:
    """Trim columns at each end where total |contribution| < trim_frac * peak."""
    col_mag = np.abs(cwm).sum(axis=0)
    threshold = trim_frac * col_mag.max() if col_mag.max() > 0 else 0.0
    above = np.where(col_mag > threshold)[0]
    if len(above) == 0:
        return cwm
    return cwm[:, above[0] : above[-1] + 1]


def _logo_b64(cwm: np.ndarray, height_inches: float = 1.5, *, trim: bool = True) -> str:
    """Render a (4, L) CWM sequence logo as a crisp, compact base64-encoded SVG."""
    cwm_show = _trim_cwm(cwm) if trim else cwm
    L = max(1, int(cwm_show.shape[1]))

    col_step = 20.0
    col_w = 19.0
    pad_x = 4.0
    pad_y = 4.0
    svg_h = max(40.0, float(height_inches) * 44.0)
    inner_h = svg_h - 2.0 * pad_y
    svg_w = max(L * col_step + 2.0 * pad_x, 80.0)
    x_offset = (svg_w - L * col_step) * 0.5

    pos = np.maximum(cwm_show, 0.0)
    neg = np.minimum(cwm_show, 0.0)
    pos_ord = np.argsort(pos, axis=0)
    neg_ord = np.argsort(neg, axis=0)[::-1, :]
    pos_cum = np.asarray(
        np.take_along_axis(
            np.cumsum(np.take_along_axis(pos, pos_ord, axis=0), axis=0),
            np.argsort(pos_ord, axis=0),
            axis=0,
        ),
        dtype=np.float64,
    )
    neg_cum = np.asarray(
        np.take_along_axis(
            np.cumsum(np.take_along_axis(neg, neg_ord, axis=0), axis=0),
            np.argsort(neg_ord, axis=0),
            axis=0,
        ),
        dtype=np.float64,
    )
    bottoms = pos_cum + neg_cum - cwm_show

    y_max = max(0.0, float(np.max(pos_cum)) if pos_cum.size else 0.0)
    y_min = min(0.0, float(np.min(neg_cum)) if neg_cum.size else 0.0)
    span = y_max - y_min

    glyphs = _svg_glyph_paths()
    defs = "".join(f'<path id="g{g}" d="{glyphs[g]}"/>' for g in _ALPHABET)
    elems: list[str] = []

    if span > 0.0:
        scale_y = inner_h / span
        zero_y = pad_y + y_max * scale_y
        elems.append(
            f'<line x1="0" y1="{zero_y:.2f}" x2="{svg_w:.2f}" y2="{zero_y:.2f}" '
            'stroke="#111" stroke-width="0.7"/>'
        )
        min_h = 1e-4 * span
        for b_idx, glyph in enumerate(_ALPHABET):
            color = _COLORS[glyph]
            h_row = cwm_show[b_idx]
            bot_row = bottoms[b_idx]
            for j in range(L):
                h = float(h_row[j])
                if abs(h) <= min_h:
                    continue
                x = x_offset + j * col_step + 0.5
                y = pad_y + (y_max - (float(bot_row[j]) + h)) * scale_y
                sy = h * scale_y
                elems.append(
                    f'<use href="#g{glyph}" fill="{color}" '
                    f'transform="translate({x:.2f},{y:.2f}) scale({col_w:.2f},{sy:.2f})"/>'
                )
    else:
        zero_y = svg_h * 0.5
        elems.append(
            f'<line x1="0" y1="{zero_y:.2f}" x2="{svg_w:.2f}" y2="{zero_y:.2f}" '
            'stroke="#111" stroke-width="0.7"/>'
        )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{svg_w:.0f}" height="{svg_h:.0f}" '
        f'viewBox="0 0 {svg_w:.1f} {svg_h:.1f}">'
        f"<defs>{defs}</defs>"
        f"{''.join(elems)}</svg>"
    )
    return base64.b64encode(svg.encode("utf-8")).decode("ascii")


def _fmt_tick(v: float) -> str:
    """Format a compact human-readable axis tick value."""
    av = abs(v)
    if av == 0.0:
        return "0"
    if av >= 10000.0:
        return f"{v / 1000.0:.0f}k"
    if av >= 100.0:
        return f"{v:.0f}"
    return f"{v:.2g}"


def _svg_hist_b64(
    values: np.ndarray,
    *,
    n_bins: int,
    color: str,
    xlabel: str,
    ylabel: str,
    width: float = 340.0,
    height: float = 190.0,
) -> str:
    """Render a crisp pure-Python vector SVG histogram as base64."""
    ml, mr, mt, mb = 48.0, 12.0, 12.0, 34.0
    pw = width - ml - mr
    ph = height - mt - mb
    elems: list[str] = [
        f'<line x1="{ml:.1f}" y1="{mt:.1f}" x2="{ml:.1f}" y2="{mt + ph:.1f}" '
        'stroke="#333" stroke-width="1"/>',
        f'<line x1="{ml:.1f}" y1="{mt + ph:.1f}" x2="{ml + pw:.1f}" y2="{mt + ph:.1f}" '
        'stroke="#333" stroke-width="1"/>',
    ]

    if values.size > 0:
        vmin = float(values.min())
        vmax = float(values.max())
        if vmax <= vmin:
            vmax = vmin + 1.0
        counts, edges = np.histogram(values, bins=max(1, n_bins), range=(vmin, vmax))
        cmax = max(1, int(np.max(counts)))
        x_span = edges[-1] - edges[0]
        for i, cnt in enumerate(counts):
            if cnt <= 0:
                continue
            x0 = ml + (float(edges[i]) - float(edges[0])) / x_span * pw
            x1 = ml + (float(edges[i + 1]) - float(edges[0])) / x_span * pw
            bw = max(0.8, x1 - x0 - 0.6)
            bh = (cnt / cmax) * ph
            y0 = mt + ph - bh
            elems.append(
                f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{bw:.2f}" height="{bh:.2f}" '
                f'fill="{color}" stroke="#fff" stroke-width="0.5"/>'
            )

        for frac in (0.0, 0.333, 0.667, 1.0):
            xv = vmin + frac * (vmax - vmin)
            xp = ml + frac * pw
            elems.append(
                f'<line x1="{xp:.1f}" y1="{mt + ph:.1f}" x2="{xp:.1f}" y2="{mt + ph + 3.5:.1f}" '
                'stroke="#333" stroke-width="0.8"/>'
                f'<text x="{xp:.1f}" y="{mt + ph + 13.5:.1f}" text-anchor="middle" '
                f'font-size="9" fill="#444">{_fmt_tick(xv)}</text>'
            )
        for frac in (0.0, 0.5, 1.0):
            yv = frac * cmax
            yp = mt + ph - frac * ph
            elems.append(
                f'<line x1="{ml - 3.5:.1f}" y1="{yp:.1f}" x2="{ml:.1f}" y2="{yp:.1f}" '
                'stroke="#333" stroke-width="0.8"/>'
                f'<text x="{ml - 6.0:.1f}" y="{yp + 3.0:.1f}" text-anchor="end" '
                f'font-size="9" fill="#444">{_fmt_tick(yv)}</text>'
            )
    else:
        elems.append(
            f'<text x="{ml + pw * 0.5:.1f}" y="{mt + ph * 0.5:.1f}" text-anchor="middle" '
            'font-size="10" fill="#999">No hits</text>'
        )

    xl_esc = _html.escape(xlabel)
    yl_esc = _html.escape(ylabel)
    elems.append(
        f'<text x="{ml + pw * 0.5:.1f}" y="{height - 5.0:.1f}" text-anchor="middle" '
        f'font-size="10" fill="#222">{xl_esc}</text>'
        f'<text x="12" y="{mt + ph * 0.5:.1f}" text-anchor="middle" font-size="10" '
        f'fill="#222" transform="rotate(-90 12 {mt + ph * 0.5:.1f})">{yl_esc}</text>'
    )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}" '
        'font-family="-apple-system,BlinkMacSystemFont,sans-serif">'
        f"{''.join(elems)}</svg>"
    )
    return base64.b64encode(svg.encode("utf-8")).decode("ascii")


def _alpha_hist_b64(alphas: np.ndarray) -> str:
    arr = np.asarray(alphas, dtype=np.float64)
    n_bins = min(50, max(5, len(arr) // 5)) if len(arr) > 0 else 5
    return _svg_hist_b64(arr, n_bins=n_bins, color="#4C8BB5", xlabel="α", ylabel="Count")


def _hits_per_seq_hist_b64(counts: list[int]) -> str:
    """Histogram of per-sequence hit counts for a single motif (vector SVG)."""
    arr = np.asarray(counts, dtype=np.float64) if counts else np.empty(0, dtype=np.float64)
    n_bins = min(int(np.max(arr)) + 1, 30) if arr.size > 0 else 5
    return _svg_hist_b64(
        arr, n_bins=n_bins, color="#E87C53", xlabel="Hits per sequence", ylabel="Sequences"
    )


def _metaplot_b64(
    mp: MotifMetaplot,
    *,
    signal_label: str = "Signal",
    thumbnail: bool = False,
) -> str:
    """Render a hit-centered signal metaplot (stranded or unstranded) to base64 SVG."""
    x = mp.positions
    flank = max(1, int(mp.flank))
    half_m = 0.5 * mp.motif_length

    if thumbnail:
        w, h = 190.0, 68.0
        ml, mr, mt, mb = 3.0, 3.0, 4.0, 4.0
    else:
        w, h = 440.0, 225.0
        ml, mr, mt, mb = 52.0, 14.0, 22.0, 36.0

    pw = w - ml - mr
    ph = h - mt - mb
    elems: list[str] = []

    if mp.n_hits_used > 0 and x.size > 0:
        has_anti = bool(mp.stranded and mp.antisense is not None)
        if has_anti:
            assert mp.antisense is not None
            neg_a = -mp.antisense
            if not thumbnail and mp.antisense_sem is not None:
                y_hi = max(0.0, float((mp.sense + mp.sense_sem).max()))
                y_lo = min(0.0, float((neg_a - mp.antisense_sem).min()))
            else:
                y_hi = max(0.0, float(mp.sense.max()))
                y_lo = min(0.0, float(neg_a.min()))
        else:
            neg_a = None
            if not thumbnail:
                y_hi = max(0.0, float((mp.sense + mp.sense_sem).max()))
                y_lo = min(0.0, float((mp.sense - mp.sense_sem).min()))
            else:
                y_hi = max(0.0, float(mp.sense.max()))
                y_lo = min(0.0, float(mp.sense.min()))

        if y_hi <= y_lo:
            y_hi = y_lo + 1.0
        pad_v = 0.06 * (y_hi - y_lo)
        y_hi += pad_v
        if y_lo < 0.0:
            y_lo -= pad_v
        y_span = y_hi - y_lo

        xs = ml + (x + flank) / (2.0 * flank) * pw
        zero_y = mt + (y_hi - 0.0) / y_span * ph
        center_x = ml + 0.5 * pw

        if half_m > 0:
            rx0 = ml + (max(-flank, -half_m) + flank) / (2.0 * flank) * pw
            rx1 = ml + (min(flank, half_m) + flank) / (2.0 * flank) * pw
            elems.append(
                f'<rect x="{rx0:.1f}" y="{mt:.1f}" width="{max(1.0, rx1 - rx0):.1f}" '
                f'height="{ph:.1f}" fill="#e9ecef" opacity="0.88"/>'
            )

        elems.append(
            f'<line x1="{center_x:.1f}" y1="{mt:.1f}" x2="{center_x:.1f}" y2="{mt + ph:.1f}" '
            'stroke="#868e96" stroke-width="0.8" stroke-dasharray="2,2"/>'
        )

        def _render_curve(vals: np.ndarray, sem: np.ndarray | None, color: str) -> None:
            ys = mt + (y_hi - vals) / y_span * ph
            pts = " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(xs, ys))
            fill_pts = f"{xs[0]:.1f},{zero_y:.1f} {pts} {xs[-1]:.1f},{zero_y:.1f}"
            elems.append(
                f'<polygon points="{fill_pts}" fill="{color}" '
                f'opacity="{"0.22" if thumbnail else "0.15"}"/>'
            )
            if not thumbnail and sem is not None:
                y_up = mt + (y_hi - (vals + sem)) / y_span * ph
                y_dn = mt + (y_hi - (vals - sem)) / y_span * ph
                band = (
                    " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(xs, y_up))
                    + " "
                    + " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(xs[::-1], y_dn[::-1]))
                )
                elems.append(f'<polygon points="{band}" fill="{color}" opacity="0.26"/>')
            elems.append(
                f'<polyline points="{pts}" fill="none" stroke="{color}" '
                f'stroke-width="{"1.1" if thumbnail else "1.5"}"/>'
            )

        _render_curve(mp.sense, mp.sense_sem, "#1f77b4")
        if has_anti and neg_a is not None:
            _render_curve(neg_a, mp.antisense_sem, "#d62839")
            elems.append(
                f'<line x1="{ml:.1f}" y1="{zero_y:.1f}" x2="{ml + pw:.1f}" y2="{zero_y:.1f}" '
                'stroke="#222" stroke-width="0.6"/>'
            )

        if not thumbnail:
            elems.append(
                f'<line x1="{ml:.1f}" y1="{mt:.1f}" x2="{ml:.1f}" y2="{mt + ph:.1f}" '
                'stroke="#333" stroke-width="1"/>'
                f'<line x1="{ml:.1f}" y1="{mt + ph:.1f}" x2="{ml + pw:.1f}" y2="{mt + ph:.1f}" '
                'stroke="#333" stroke-width="1"/>'
            )
            for xv in (-flank, -flank // 2, 0, flank // 2, flank):
                xp = ml + (xv + flank) / (2.0 * flank) * pw
                elems.append(
                    f'<line x1="{xp:.1f}" y1="{mt + ph:.1f}" x2="{xp:.1f}" '
                    f'y2="{mt + ph + 3.5:.1f}" stroke="#333" stroke-width="0.8"/>'
                    f'<text x="{xp:.1f}" y="{mt + ph + 14.0:.1f}" text-anchor="middle" '
                    f'font-size="9" fill="#444">{xv}</text>'
                )
            y_ticks = (y_lo, 0.0, y_hi) if y_lo < 0.0 else (0.0, 0.5 * y_hi, y_hi)
            for yv in y_ticks:
                yp = mt + (y_hi - yv) / y_span * ph
                elems.append(
                    f'<line x1="{ml - 3.5:.1f}" y1="{yp:.1f}" x2="{ml:.1f}" y2="{yp:.1f}" '
                    'stroke="#333" stroke-width="0.8"/>'
                    f'<text x="{ml - 6.0:.1f}" y="{yp + 3.0:.1f}" text-anchor="end" '
                    f'font-size="9" fill="#444">{_fmt_tick(yv)}</text>'
                )
            mode_tag = "stranded" if mp.stranded else "unstranded"
            sl_esc = _html.escape(signal_label)
            elems.append(
                f'<text x="{ml:.1f}" y="13" font-size="9.5" fill="#444">'
                f"Hit-centered metaplot ({mode_tag}, n = {mp.n_hits_used:,}, ±SEM)</text>"
                f'<text x="{ml + pw * 0.5:.1f}" y="{h - 5.0:.1f}" text-anchor="middle" '
                'font-size="10" fill="#222">Distance from motif center (bp, 5\' → 3\')</text>'
                f'<text x="13" y="{mt + ph * 0.5:.1f}" text-anchor="middle" font-size="10" '
                f'fill="#222" transform="rotate(-90 13 {mt + ph * 0.5:.1f})">{sl_esc}</text>'
            )
            lx = ml + pw - 92.0
            elems.append(
                f'<line x1="{lx:.1f}" y1="{mt + 8:.1f}" x2="{lx + 14:.1f}" y2="{mt + 8:.1f}" '
                'stroke="#1f77b4" stroke-width="1.8"/>'
                f'<text x="{lx + 18:.1f}" y="{mt + 11:.1f}" font-size="8.5" fill="#222">'
                f"{'Sense (+)' if has_anti else 'Mean signal'}</text>"
            )
            if has_anti:
                elems.append(
                    f'<line x1="{lx:.1f}" y1="{mt + 20:.1f}" x2="{lx + 14:.1f}" '
                    f'y2="{mt + 20:.1f}" stroke="#d62839" stroke-width="1.8"/>'
                    f'<text x="{lx + 18:.1f}" y="{mt + 23:.1f}" font-size="8.5" fill="#222">'
                    "Antisense (−)</text>"
                )
    else:
        msg = "n=0" if thumbnail else "No in-bounds hits for metaplot"
        elems.append(
            f'<text x="{w * 0.5:.1f}" y="{h * 0.5:.1f}" text-anchor="middle" '
            f'font-size="{"8" if thumbnail else "10"}" fill="#888">{msg}</text>'
        )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0f}" height="{h:.0f}" '
        f'viewBox="0 0 {w:.0f} {h:.0f}" '
        'font-family="-apple-system,BlinkMacSystemFont,sans-serif">'
        f"{''.join(elems)}</svg>"
    )
    return base64.b64encode(svg.encode("utf-8")).decode("ascii")

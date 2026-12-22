"""HTML report generation from hmmmph annotation results.

Produces a self-contained Fi-NeMo-style QC report including:
- Overview KPI cards (hit counts, seqlet recall, strand recall, R^2, CWM similarity, overlap)
- Hit vs. TF-MoDISco seqlet log-log scatter (with Pearson r and Spearman rho)
- Genome-wide per-sequence hit density distribution
- Per-motif recall vs. Hit-Seqlet CWM similarity diagnostic scatter
- Side-by-side Empirical Hit CWM (FC/RC) vs. TF-MoDISco CWM (FC/RC) logos
- Hit-centered signal metaplots for both stranded (e.g. PRO-cap) and unstranded
  (e.g. ATAC-seq, ChIP-seq) assays from BigWig or NumPy .npz tracks
- Motif co-occurrence heatmap and per-motif detail cards
- Optional Fi-NeMo-compatible TSV exports (motif_report.tsv, motif_occurrences.tsv)
"""

from __future__ import annotations

import base64
import csv
import html as _html
import io
import resource
import sys
import time
from collections import defaultdict
from datetime import date as _date
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from jinja2 import Template
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch
from matplotlib.path import Path as MplPath
from matplotlib.patheffects import AbstractPathEffect
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

from hmmmph.eval import EvalReport, evaluate_annotations
from hmmmph.io import (
    load_annotations,
    load_attribution_batch,
    load_contrib_scores,
    load_motifs,
    load_region_intervals,
    load_region_intervals_bed,
    load_seqlet_counts,
    load_seqlet_intervals,
    peek_npz_seq_len,
    trim_motifs_by_contrib_scores,
)
from hmmmph.metaplot import (
    MotifMetaplot,
    compute_metaplots_from_array,
    compute_metaplots_from_bigwigs,
    load_signal_npz,
)
from hmmmph.types import Annotation, AttributionMap, Motif

# ── DNA alphabet ──────────────────────────────────────────────────────────────

_ALPHABET = "ACGT"
_COLORS = {"A": "#109648", "C": "#255C99", "G": "#F7B32B", "T": "#D62839"}
_FONT = FontProperties(weight="bold")

# ── Logo rendering (adapted from FiNeMo) ─────────────────────────────────────


class _LogoGlyph(AbstractPathEffect):
    """Path effect that renders a letter as a unit-height, width-normalised glyph."""

    def __init__(self, glyph, ref_glyph="E", font_props=None, offset=(0.0, 0.0), **kwargs):
        super().__init__(offset)
        path_orig = TextPath((0, 0), glyph, size=1, prop=font_props)
        dims = path_orig.get_extents()
        ref_dims = TextPath((0, 0), ref_glyph, size=1, prop=font_props).get_extents()
        h_scale = 1 / dims.height
        ref_width = max(dims.width, ref_dims.width)
        w_scale = 1 / ref_width
        w_shift = (1 - dims.width / ref_width) / 2
        stretch = (
            Affine2D()
            .translate(tx=-dims.x0, ty=-dims.y0)
            .scale(sx=w_scale, sy=h_scale)
            .translate(tx=w_shift, ty=0)
        )
        self.path = stretch.transform_path(path_orig)
        self._gc = kwargs

    def draw_path(self, renderer, gc, tpath, affine, rgbFace):
        return renderer.draw_path(gc, self.path, affine, rgbFace)


def _render_logo(ax, heights: np.ndarray) -> None:
    """Draw a (4, L) CWM as a stacked sequence logo on *ax*."""
    pos = np.clip(heights, 0, None)
    neg = np.clip(heights, None, 0)
    pos_ord = np.argsort(pos, axis=0)
    neg_ord = np.argsort(neg, axis=0)[::-1, :]
    pos_cum = np.take_along_axis(
        np.cumsum(np.take_along_axis(pos, pos_ord, axis=0), axis=0),
        np.argsort(pos_ord, axis=0),
        axis=0,
    )
    neg_cum = np.take_along_axis(
        np.cumsum(np.take_along_axis(neg, neg_ord, axis=0), axis=0),
        np.argsort(neg_ord, axis=0),
        axis=0,
    )
    bottoms = pos_cum + neg_cum - heights
    x = np.arange(heights.shape[1])
    for glyph, height, bottom in zip(_ALPHABET, heights, bottoms):
        ax.bar(
            x,
            height,
            0.95,
            bottom=bottom,
            path_effects=[_LogoGlyph(glyph, font_props=_FONT)],
            color=_COLORS[glyph],
        )
    ax.axhline(zorder=-1, linewidth=0.5, color="black")
    ax.margins(x=0, y=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])


def _trim_cwm(cwm: np.ndarray, trim_frac: float = 0.08) -> np.ndarray:
    """Trim columns at each end where total |contribution| < trim_frac * peak."""
    col_mag = np.abs(cwm).sum(axis=0)
    threshold = trim_frac * col_mag.max() if col_mag.max() > 0 else 0.0
    above = np.where(col_mag > threshold)[0]
    if len(above) == 0:
        return cwm
    return cwm[:, above[0] : above[-1] + 1]


# ── Figure -> base64 PNG ──────────────────────────────────────────────────────


def _fig_to_b64(fig, dpi: int = 100) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


# ── Math helpers ──────────────────────────────────────────────────────────────


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy Spearman rank correlation (returns nan if < 2 points or constant)."""
    if x.size < 2 or y.size < 2:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    sx = float(np.std(rx))
    sy = float(np.std(ry))
    if sx == 0.0 or sy == 0.0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return float("nan")
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx == 0.0 or sy == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _compute_empirical_hit_cwms(
    hits_by_seq: dict[str, list[Annotation]],
    attr_maps: list[AttributionMap],
    motifs: list[Motif],
    sequence_ids: list[str],
) -> dict[str, np.ndarray]:
    """Compute empirical OHE-projected Hit CWM ``(4, L)`` per motif (oriented to ``+`` strand)."""
    motif_map = {m.name: m for m in motifs if m.strand == "+"}
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = defaultdict(int)

    for sid, am in zip(sequence_ids, attr_maps):
        seq_hits = hits_by_seq.get(sid)
        if not seq_hits:
            continue
        N = am.length
        base_idx = am.base_indices()
        proj = np.zeros_like(am.attributions, dtype=np.float64)
        proj[base_idx, np.arange(N)] = am.attributions[base_idx, np.arange(N)]

        for h in seq_hits:
            motif = motif_map.get(h.motif_name)
            if motif is None:
                continue
            L = motif.length
            hit_len = h.end - h.start
            if hit_len == L:
                s, e = h.start, h.end
            else:
                center = (h.start + h.end) // 2
                s = center - L // 2
                e = s + L
            if s < 0 or e > N:
                continue
            win = proj[:, s:e]
            if h.strand == "-":
                win = win[::-1, ::-1]
            if h.motif_name not in sums:
                sums[h.motif_name] = np.zeros((4, L), dtype=np.float64)
            sums[h.motif_name] += win
            counts[h.motif_name] += 1

    return {name: sums[name] / cnt for name, cnt in counts.items() if cnt > 0}


# ── Individual plot builders ──────────────────────────────────────────────────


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
    return {
        glyph: _mpl_path_to_svg_d(_LogoGlyph(glyph, font_props=_FONT).path)
        for glyph in _ALPHABET
    }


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

    pos = np.clip(cwm_show, 0.0, None)
    neg = np.clip(cwm_show, None, 0.0)
    pos_ord = np.argsort(pos, axis=0)
    neg_ord = np.argsort(neg, axis=0)[::-1, :]
    pos_cum = np.take_along_axis(
        np.cumsum(np.take_along_axis(pos, pos_ord, axis=0), axis=0),
        np.argsort(pos_ord, axis=0),
        axis=0,
    )
    neg_cum = np.take_along_axis(
        np.cumsum(np.take_along_axis(neg, neg_ord, axis=0), axis=0),
        np.argsort(neg_ord, axis=0),
        axis=0,
    )
    bottoms = pos_cum + neg_cum - cwm_show

    y_max = max(0.0, float(pos_cum.max()) if pos_cum.size else 0.0)
    y_min = min(0.0, float(neg_cum.min()) if neg_cum.size else 0.0)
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
                bot = float(bot_row[j])
                if h > 0.0:
                    y_top = pad_y + (y_max - (bot + h)) * scale_y
                    h_px = h * scale_y
                    elems.append(
                        f'<use href="#g{glyph}" fill="{color}" '
                        f'transform="translate({x:.2f},{y_top:.2f}) '
                        f'scale({col_w:.2f},{h_px:.2f})"/>'
                    )
                else:
                    y_bot = pad_y + (y_max - (bot + h)) * scale_y
                    h_px = (-h) * scale_y
                    elems.append(
                        f'<use href="#g{glyph}" fill="{color}" '
                        f'transform="translate({x:.2f},{y_bot:.2f}) '
                        f'scale({col_w:.2f},{-h_px:.2f})"/>'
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
    if av >= 1.0:
        return f"{v:.2g}"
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
        cmax = max(1, int(counts.max()))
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

        # X ticks (4 evenly spaced)
        for frac in (0.0, 0.333, 0.667, 1.0):
            xv = vmin + frac * (vmax - vmin)
            xp = ml + frac * pw
            elems.append(
                f'<line x1="{xp:.1f}" y1="{mt + ph:.1f}" x2="{xp:.1f}" y2="{mt + ph + 3.5:.1f}" '
                'stroke="#333" stroke-width="0.8"/>'
                f'<text x="{xp:.1f}" y="{mt + ph + 13.5:.1f}" text-anchor="middle" '
                f'font-size="9" fill="#444">{_fmt_tick(xv)}</text>'
            )
        # Y ticks (0, mid, max)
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
    n_bins = min(int(arr.max()) + 1, 30) if arr.size > 0 else 5
    return _svg_hist_b64(
        arr, n_bins=n_bins, color="#E87C53", xlabel="Hits per sequence", ylabel="Sequences"
    )


def _hit_density_hist_b64(total_hits_per_seq: list[int]) -> str:
    """Genome-wide hit density histogram (total hits per evaluated sequence)."""
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    if total_hits_per_seq:
        arr = np.asarray(total_hits_per_seq, dtype=np.int64)
        cap = int(np.percentile(arr, 99.5)) if arr.size > 20 else int(arr.max())
        cap = max(cap, 1)
        clipped = np.clip(arr, 0, cap)
        bins = np.arange(0, cap + 2) - 0.5 if cap <= 40 else min(40, cap + 1)
        ax.hist(clipped, bins=bins, color="#4C8BB5", edgecolor="white", linewidth=0.5)
        mean_v = float(arr.mean())
        med_v = float(np.median(arr))
        ax.axvline(
            mean_v, color="#D62839", linestyle="--", linewidth=1.2, label=f"Mean = {mean_v:.2f}"
        )
        ax.axvline(
            med_v, color="#109648", linestyle=":", linewidth=1.3, label=f"Median = {med_v:.1f}"
        )
        ax.legend(fontsize=8, frameon=False)
    ax.set_xlabel("Total motif hits per sequence", fontsize=9)
    ax.set_ylabel("Number of sequences", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.5)
    return _fig_to_b64(fig)


def _hit_vs_seqlet_scatter_b64(
    names: list[str],
    hit_counts: list[int],
    seqlet_counts: list[int],
) -> str:
    """Log-log scatter of hmmmph hit counts vs TFModisco seqlet counts."""
    x = np.array(seqlet_counts, dtype=float)
    y = np.array(hit_counts, dtype=float)
    colors = ["#4C8BB5" if "pos" in n else "#E87C53" for n in names]

    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.scatter(x + 1, y + 1, c=colors, alpha=0.8, s=38, zorder=3)

    all_vals = np.concatenate([x[x > 0], y[y > 0]])
    if len(all_vals) == 0:
        all_vals = np.array([1.0])
    lim_lo = max(0.5, all_vals.min() * 0.5)
    lim_hi = all_vals.max() * 3
    ref = np.array([lim_lo, lim_hi])
    ax.plot(ref, ref, "k--", linewidth=0.8, label="1:1", zorder=2)
    ax.plot(ref, ref * 10, "--", color="#aaa", linewidth=0.6, label="10:1", zorder=2)
    ax.plot(ref, ref * 0.1, "--", color="#aaa", linewidth=0.6, label="0.1:1", zorder=2)

    with_seqlets = [(i, n) for i, n in enumerate(names) if x[i] > 0]
    if with_seqlets:
        ratios = [abs(np.log10((y[i] + 1) / (x[i] + 1))) for i, _ in with_seqlets]
        top = sorted(zip(ratios, with_seqlets), reverse=True)[:6]
        for _, (i, n) in top:
            ax.annotate(
                _abbrev(n),
                (x[i] + 1, y[i] + 1),
                fontsize=6.5,
                xytext=(4, 2),
                textcoords="offset points",
            )

    r_log = _pearson_corr(np.log10(x + 1), np.log10(y + 1))
    rho = _spearman_corr(x, y)
    if not np.isnan(r_log) and not np.isnan(rho):
        ax.set_title(f"log10 Pearson r = {r_log:.3f}  |  Spearman ρ = {rho:.3f}", fontsize=9)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_xlabel("TF-MoDISco seqlets (+1)", fontsize=9)
    ax.set_ylabel("hmmmph hits (+1)", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    legend2 = ax.legend(
        handles=[
            Patch(color="#4C8BB5", label="pos patterns"),
            Patch(color="#E87C53", label="neg patterns"),
        ],
        fontsize=8,
        frameon=False,
        loc="upper left",
    )
    ax.add_artist(legend2)
    fig.tight_layout(pad=0.5)
    return _fig_to_b64(fig)


def _qc_recall_vs_cwm_scatter_b64(summary_rows: list[dict]) -> str:
    """Diagnostic scatter of per-motif Seqlet Recall vs Hit-Seqlet CWM Cosine Similarity."""
    pts = [
        r
        for r in summary_rows
        if r.get("cwm_cos_proj") is not None
        and not np.isnan(r["cwm_cos_proj"])
        and r.get("seqlet_recall") is not None
        and not np.isnan(r["seqlet_recall"])
    ]
    if not pts:
        return ""

    x = np.array([r["cwm_cos_proj"] for r in pts], dtype=float)
    y = np.array([r["seqlet_recall"] for r in pts], dtype=float)
    sizes = np.array([25 + 25 * np.log10(r["hit_count"] + 1) for r in pts], dtype=float)
    colors = ["#4C8BB5" if "pos" in r["name"] else "#E87C53" for r in pts]

    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.scatter(x, y, s=sizes, c=colors, alpha=0.8, edgecolors="white", linewidth=0.5, zorder=3)
    ax.axvline(0.85, color="#c0392b", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axhline(0.7, color="#888", linestyle=":", linewidth=0.8, alpha=0.6)

    # Label worst CWM similarity or lowest-recall large motifs
    scored = sorted(
        range(len(pts)),
        key=lambda i: (x[i] < 0.85, -y[i], -pts[i]["hit_count"]),
        reverse=True,
    )
    for i in scored[:6]:
        ax.annotate(
            _abbrev(pts[i]["name"]),
            (x[i], y[i]),
            fontsize=6.5,
            xytext=(4, 2),
            textcoords="offset points",
        )

    ax.set_xlim(min(0.5, float(x.min()) - 0.05), 1.03)
    ax.set_ylim(-0.04, 1.05)
    ax.set_xlabel("Hit–Seqlet CWM Cosine Similarity (projected)", fontsize=9)
    ax.set_ylabel("TF-MoDISco Seqlet Recall", fontsize=9)
    ax.set_title("Per-Motif Hit Quality (size ∝ log10 hits)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.5)
    return _fig_to_b64(fig)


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

        # Sense curve + fill + optional ±SEM band
        ys_s = mt + (y_hi - mp.sense) / y_span * ph
        pts_s = " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(xs, ys_s))
        fill_s = f"{xs[0]:.1f},{zero_y:.1f} {pts_s} {xs[-1]:.1f},{zero_y:.1f}"
        elems.append(
            f'<polygon points="{fill_s}" fill="#1f77b4" '
            f'opacity="{"0.22" if thumbnail else "0.15"}"/>'
        )
        if not thumbnail:
            ys_hi = mt + (y_hi - (mp.sense + mp.sense_sem)) / y_span * ph
            ys_lo = mt + (y_hi - (mp.sense - mp.sense_sem)) / y_span * ph
            band_s = (
                " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(xs, ys_hi))
                + " "
                + " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(xs[::-1], ys_lo[::-1]))
            )
            elems.append(f'<polygon points="{band_s}" fill="#1f77b4" opacity="0.26"/>')
        elems.append(
            f'<polyline points="{pts_s}" fill="none" stroke="#1f77b4" '
            f'stroke-width="{"1.1" if thumbnail else "1.5"}"/>'
        )

        if has_anti and neg_a is not None:
            ys_a = mt + (y_hi - neg_a) / y_span * ph
            pts_a = " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(xs, ys_a))
            fill_a = f"{xs[0]:.1f},{zero_y:.1f} {pts_a} {xs[-1]:.1f},{zero_y:.1f}"
            elems.append(
                f'<polygon points="{fill_a}" fill="#d62839" '
                f'opacity="{"0.22" if thumbnail else "0.15"}"/>'
            )
            if not thumbnail and mp.antisense_sem is not None:
                ya_hi = mt + (y_hi - (neg_a + mp.antisense_sem)) / y_span * ph
                ya_lo = mt + (y_hi - (neg_a - mp.antisense_sem)) / y_span * ph
                band_a = (
                    " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(xs, ya_hi))
                    + " "
                    + " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(xs[::-1], ya_lo[::-1]))
                )
                elems.append(f'<polygon points="{band_a}" fill="#d62839" opacity="0.26"/>')
            elems.append(
                f'<polyline points="{pts_a}" fill="none" stroke="#d62839" '
                f'stroke-width="{"1.1" if thumbnail else "1.5"}"/>'
            )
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
                "font-size=\"10\" fill=\"#222\">Distance from motif center (bp, 5' → 3')</text>"
                f'<text x="13" y="{mt + ph * 0.5:.1f}" text-anchor="middle" font-size="10" '
                f'fill="#222" transform="rotate(-90 13 {mt + ph * 0.5:.1f})">{sl_esc}</text>'
            )
            lx = ml + pw - 92.0
            elems.append(
                f'<line x1="{lx:.1f}" y1="{mt + 8:.1f}" x2="{lx + 14:.1f}" y2="{mt + 8:.1f}" '
                'stroke="#1f77b4" stroke-width="1.8"/>'
                f'<text x="{lx + 18:.1f}" y="{mt + 11:.1f}" font-size="8.5" fill="#222">'
                f'{"Sense (+)" if has_anti else "Mean signal"}</text>'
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


def _cooccurrence_b64(matrix: np.ndarray, names: list[str]) -> str:
    n = len(names)
    diag = np.diag(matrix).astype(float)
    diag[diag == 0] = 1.0
    norm = matrix / np.sqrt(diag[:, None] * diag[None, :])
    short = [_abbrev(name) for name in names]
    size = max(4.0, n * 0.45)
    fig, ax = plt.subplots(figsize=(size, size), layout="constrained")
    cax = ax.imshow(norm, vmin=0, vmax=1, cmap="Blues", aspect="equal")
    ax.set_xticks(range(n))
    ax.set_xticklabels(short, rotation=90, fontsize=max(5, 9 - n // 5))
    ax.set_yticks(range(n))
    ax.set_yticklabels(short, fontsize=max(5, 9 - n // 5))
    fig.colorbar(cax, ax=ax, shrink=0.6, label="Normalised co-occurrence")
    return _fig_to_b64(fig)


def _abbrev(name: str) -> str:
    """pos_pattern_0 -> +/0, neg_pattern_1 -> -/1."""
    try:
        parts = name.rsplit("_", 1)
        num = parts[-1]
        sign = "+" if "pos" in parts[0] else "-"
        return f"{sign}/{num}"
    except (ValueError, IndexError):
        return name


def _fmt_opt(val: float | None, fmt: str = "{:.3f}") -> str:
    if val is None or np.isnan(val):
        return "—"
    return fmt.format(val)


# ── Companion Fi-NeMo-compatible TSV exports ──────────────────────────────────


def _write_companion_tsvs(
    tsv_dir: Path,
    summary_rows: list[dict],
    motif_names: list[str],
    hits_per_seq_by_motif: dict[str, dict[str, int]],
    all_seq_ids: list[str],
) -> None:
    tsv_dir.mkdir(parents=True, exist_ok=True)

    # 1. motif_report.tsv (Fi-NeMo-like per-motif QC table)
    report_path = tsv_dir / "motif_report.tsv"
    fieldnames = [
        "motif_name",
        "length",
        "num_hits",
        "num_seqlets",
        "hits_per_seqlet",
        "hits_per_seq",
        "num_seqs_with_hit",
        "strand_pos_frac",
        "mean_alpha",
        "median_alpha",
        "alpha_p25",
        "alpha_p75",
        "frac_low_alpha",
        "seqlet_recall",
        "strand_recall",
        "any_motif_recall",
        "median_center_offset_bp",
        "cwm_similarity_proj",
        "cwm_similarity_hyp",
        "metaplot_hits_used",
    ]
    with report_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for r in summary_rows:
            writer.writerow(
                {
                    "motif_name": r["name"],
                    "length": r["motif_length"],
                    "num_hits": r["hit_count"],
                    "num_seqlets": r["seqlet_count"],
                    "hits_per_seqlet": f"{r['hs_ratio']:.4f}" if r["seqlet_count"] > 0 else "nan",
                    "hits_per_seq": f"{r['hits_per_seq']:.4f}",
                    "num_seqs_with_hit": r["seq_count"],
                    "strand_pos_frac": f"{r['strand_pos_frac']:.4f}",
                    "mean_alpha": f"{r['mean_alpha']:.4f}",
                    "median_alpha": f"{r['median_alpha']:.4f}",
                    "alpha_p25": f"{r['alpha_p25']:.4f}",
                    "alpha_p75": f"{r['alpha_p75']:.4f}",
                    "frac_low_alpha": f"{r['frac_low_alpha']:.4f}",
                    "seqlet_recall": (
                        f"{r['seqlet_recall']:.4f}"
                        if r["seqlet_recall"] is not None and not np.isnan(r["seqlet_recall"])
                        else "nan"
                    ),
                    "strand_recall": (
                        f"{r['strand_recall']:.4f}"
                        if r["strand_recall"] is not None and not np.isnan(r["strand_recall"])
                        else "nan"
                    ),
                    "any_motif_recall": (
                        f"{r['any_motif_recall']:.4f}"
                        if r["any_motif_recall"] is not None and not np.isnan(r["any_motif_recall"])
                        else "nan"
                    ),
                    "median_center_offset_bp": (
                        f"{r['median_center_offset']:.2f}"
                        if r["median_center_offset"] is not None
                        and not np.isnan(r["median_center_offset"])
                        else "nan"
                    ),
                    "cwm_similarity_proj": (
                        f"{r['cwm_cos_proj']:.4f}"
                        if r["cwm_cos_proj"] is not None and not np.isnan(r["cwm_cos_proj"])
                        else "nan"
                    ),
                    "cwm_similarity_hyp": (
                        f"{r['cwm_cos_hyp']:.4f}"
                        if r["cwm_cos_hyp"] is not None and not np.isnan(r["cwm_cos_hyp"])
                        else "nan"
                    ),
                    "metaplot_hits_used": r.get("metaplot_hits_used", 0),
                }
            )

    # 2. motif_occurrences.tsv (sequence_id x motif hit count matrix)
    occ_path = tsv_dir / "motif_occurrences.tsv"
    with occ_path.open("w", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["sequence_id", *motif_names, "total"])
        for sid in all_seq_ids:
            counts = [hits_per_seq_by_motif.get(m, {}).get(sid, 0) for m in motif_names]
            writer.writerow([sid, *counts, sum(counts)])


# ── HTML template ─────────────────────────────────────────────────────────────

_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>hmmmph Motif Hit Calling Report</title>
<style>
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
       max-width: 1520px; margin: 0 auto; padding: 24px; color: #222; }
h1 { border-bottom: 2px solid #222; padding-bottom: 0.3em; margin-bottom: 0.2em; }
h2 { color: #222; margin-top: 2.2em; border-bottom: 1px solid #ddd; padding-bottom: 0.2em; }
h3 { color: #555; font-size: 0.92em; margin: 0.8em 0 0.3em; font-weight: 600; }
a { color: #1f6f9f; text-decoration: none; }
a:hover { text-decoration: underline; }
.meta { color: #777; font-size: 0.88em; margin-bottom: 1.8em; }
.cards { display: flex; gap: 0.9em; flex-wrap: wrap; margin: 1em 0 1.8em; }
.card { background: #f6f8fa; border: 1px solid #e5e8ec; border-radius: 6px;
        padding: 0.9em 1.3em; min-width: 155px; }
.card .val { font-size: 1.75em; font-weight: 700; color: #222; line-height: 1.15; }
.card .lbl { font-size: 0.8em; color: #666; margin-top: 0.25em; }
.card .sub { font-size: 0.74em; color: #888; margin-top: 0.15em; }
.qc-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
           gap: 1.6em; align-items: start; margin: 1em 0 1.5em; }
.qc-panel { background: #fff; border: 1px solid #eceff2; border-radius: 6px; padding: 1em; }
.qc-panel p { color: #777; font-size: 0.82em; margin: 0.2em 0 0.6em; }
table { border-collapse: collapse; width: 100%; font-size: 0.82em; margin-top: 0.5em; }
.table-wrap { overflow-x: auto; }
th { background: #f0f2f5; text-align: left; padding: 7px 8px;
     font-weight: 600; border-bottom: 2px solid #ccc; white-space: nowrap; }
td { padding: 5px 8px; border-bottom: 1px solid #eee; vertical-align: middle; }
tr:hover td { background: #fafafa; }
td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.warn { color: #c0392b; font-weight: 600; }
td.good { color: #1b7f46; font-weight: 600; }
img.thumb { height: 42px; display: block; }
img.mp-thumb { height: 50px; display: block; }
img.logo { max-width: 100%; max-height: 110px; display: block; margin: 0.3em 0; }
img.hist { max-width: 380px; width: 100%; display: block; }
img.metaplot { max-width: 560px; width: 100%; display: block; }
img.heatmap { max-width: 620px; width: 100%; display: block; margin: 1em 0; }
img.scatter { max-width: 100%; display: block; margin: 0.4em 0; }
.motif-section { margin: 2em 0; padding: 1.3em 1.5em; border: 1px solid #e6e9ed;
                 border-radius: 8px; background: #fcfcfd; }
.motif-stats { font-size: 0.88em; color: #555; margin: 0.3em 0 0.9em; }
.motif-stats .hs { font-weight: 600; color: #222; }
.cwm-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
            gap: 1.2em; margin: 0.6em 0 1em; }
.motif-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
              gap: 1.6em; margin-top: 0.8em; align-items: start; }
code { background: #eef1f4; padding: 1px 5px; border-radius: 3px; font-size: 0.9em; }
</style>
</head>
<body>

<h1>hmmmph Motif Hit Calling Report</h1>
<p class="meta">
  Generated {{ date }}
  &nbsp;|&nbsp; {{ n_motifs }} motifs
  &nbsp;|&nbsp; {{ n_seqs_total }} sequences
  {% if has_eval %}&nbsp;|&nbsp; Full attribution &amp; seqlet QC enabled{% endif %}
  {% if has_metaplots %}
    &nbsp;|&nbsp; {{ metaplot_mode_label }} signal metaplots (±{{ metaplot_flank }} bp)
  {% endif %}
</p>

<h2>Overview &amp; Global QC</h2>
<div class="cards">
  <div class="card">
    <div class="val">{{ "{:,}".format(total_annotations) }}</div>
    <div class="lbl">Total motif hits</div>
    <div class="sub">{{ "%.2f"|format(annotations_per_seq) }} hits / seq</div>
  </div>
  <div class="card">
    <div class="val">{{ "{:,}".format(n_seqs_annotated) }}</div>
    <div class="lbl">Sequences with ≥1 hit</div>
    <div class="sub">
      {{ "%.1f"|format(100 * n_seqs_annotated / n_seqs_total) if n_seqs_total else "0.0" }}%
      of {{ n_seqs_total }}
    </div>
  </div>
  {% if total_seqlets > 0 %}
  <div class="card">
    <div class="val">{{ "{:,}".format(total_seqlets) }}</div>
    <div class="lbl">TF-MoDISco seqlets</div>
    <div class="sub">{{ "%.1f"|format(overall_hits_per_seqlet) }}× hits / seqlets</div>
  </div>
  {% endif %}
  {% if eval_summary %}
  <div class="card">
    <div class="val">{{ eval_summary.seqlet_recall_str }}</div>
    <div class="lbl">Seqlet recall</div>
    <div class="sub">
      Strand: {{ eval_summary.strand_recall_str }} &nbsp;|&nbsp;
      Any: {{ eval_summary.any_recall_str }}
    </div>
  </div>
  <div class="card">
    <div class="val">{{ eval_summary.r2_proj_str }}</div>
    <div class="lbl">Projected R²</div>
    <div class="sub">
      Median seq: {{ eval_summary.med_r2_proj_str }} &nbsp;|&nbsp;
      Hyp R²: {{ eval_summary.r2_hyp_str }}
    </div>
  </div>
  <div class="card">
    <div class="val">{{ eval_summary.cwm_proj_str }}</div>
    <div class="lbl">Hit–Seqlet CWM sim</div>
    <div class="sub">
      Macro: {{ eval_summary.cwm_macro_str }} &nbsp;|&nbsp;
      Hyp: {{ eval_summary.cwm_hyp_str }}
    </div>
  </div>
  <div class="card">
    <div class="val">{{ eval_summary.overlap_str }}</div>
    <div class="lbl">Overlapping hits</div>
    <div class="sub">Median offset: {{ eval_summary.offset_str }} bp</div>
  </div>
  {% endif %}
</div>

<div class="qc-grid">
  {% if scatter_b64 %}
  <div class="qc-panel">
    <h3 style="margin-top:0">Hit vs. Seqlet Counts</h3>
    <p>Points above 1:1 have more hits than seqlets; blue = pos patterns, orange = neg patterns.</p>
    <img class="scatter" src="data:image/png;base64,{{ scatter_b64 }}" alt="Hit vs seqlet scatter">
  </div>
  {% endif %}
  {% if hit_density_b64 %}
  <div class="qc-panel">
    <h3 style="margin-top:0">Genome-Wide Hit Density</h3>
    <p>Distribution of total motif instances called per sequence across all evaluated sequences.</p>
    <img
      class="scatter"
      src="data:image/png;base64,{{ hit_density_b64 }}"
      alt="Hit density histogram"
    >
  </div>
  {% endif %}
  {% if qc_scatter_b64 %}
  <div class="qc-panel">
    <h3 style="margin-top:0">Per-Motif Recall vs. Hit–Seqlet CWM Similarity</h3>
    <p>
      Flags motifs with degraded hit CWM similarity (&lt;0.85, red dashed line)
      or low seqlet recall.
    </p>
    <img
      class="scatter"
      src="data:image/png;base64,{{ qc_scatter_b64 }}"
      alt="Recall vs CWM similarity"
    >
  </div>
  {% endif %}
</div>

<h2>Motif Summary &amp; CWM Comparison</h2>
<p style="color:#777;font-size:0.85em;margin:0.3em 0 0.6em;">
  Sorted by hit count (descending). Click a motif name to jump to its detailed diagnostics.
</p>
<div class="table-wrap">
<table>
<thead><tr>
  <th>Motif</th>
  <th>TF-MoDISco CWM (FC)</th>
  {% if has_eval %}<th>Hit CWM (FC)</th>{% endif %}
  {% if has_metaplots %}<th>Signal Metaplot</th>{% endif %}
  <th>L</th>
  <th>Hits</th>
  <th>Seqlets</th>
  <th>Hits/seqlets</th>
  {% if has_eval %}
  <th>Recall</th>
  <th>Strand rec</th>
  <th>CWM sim (p)</th>
  <th>CWM sim (h)</th>
  {% endif %}
  <th>Hits/seq</th>
  <th>Seqs w/ hit</th>
  <th>Mean α</th>
  <th>Median α</th>
  <th>α p25</th>
  <th>α p75</th>
  <th>% α&lt;0.5</th>
  <th>+ Strand</th>
</tr></thead>
<tbody>
{% for row in summary_rows %}
<tr>
  <td><a href="#motif-{{ row.name }}"><code>{{ row.name }}</code></a></td>
  <td>
    <img
      class="thumb"
      src="data:image/svg+xml;base64,{{ row.logo_b64 }}"
      alt="{{ row.name }}"
    >
  </td>
  {% if has_eval %}
  <td>
    {% if row.hit_logo_b64 %}
    <img
      class="thumb"
      src="data:image/svg+xml;base64,{{ row.hit_logo_b64 }}"
      alt="{{ row.name }} hit CWM"
    >
    {% else %}—{% endif %}
  </td>
  {% endif %}
  {% if has_metaplots %}
  <td>
    {% if row.metaplot_thumb_b64 %}
    <img
      class="mp-thumb"
      src="data:image/svg+xml;base64,{{ row.metaplot_thumb_b64 }}"
      alt="{{ row.name }} metaplot"
    >
    {% else %}—{% endif %}
  </td>
  {% endif %}
  <td class="num">{{ row.motif_length }}</td>
  <td class="num">{{ row.hit_count }}</td>
  <td class="num">{{ row.seqlet_count if row.seqlet_count > 0 else "—" }}</td>
  <td class="num {% if row.hs_ratio_flag %}warn{% endif %}">{{ row.hs_ratio_str }}</td>
  {% if has_eval %}
  <td class="num">{{ row.seqlet_recall_str }}</td>
  <td class="num">{{ row.strand_recall_str }}</td>
  <td class="num {% if row.cwm_low_flag %}warn{% elif row.cwm_high_flag %}good{% endif %}">
    {{ row.cwm_cos_proj_str }}
  </td>
  <td class="num">{{ row.cwm_cos_hyp_str }}</td>
  {% endif %}
  <td class="num">{{ "%.2f"|format(row.hits_per_seq) }}</td>
  <td class="num">{{ row.seq_count }} ({{ row.seq_pct }}%)</td>
  <td class="num">{{ "%.3f"|format(row.mean_alpha) }}</td>
  <td class="num">{{ "%.3f"|format(row.median_alpha) }}</td>
  <td class="num">{{ "%.3f"|format(row.alpha_p25) }}</td>
  <td class="num">{{ "%.3f"|format(row.alpha_p75) }}</td>
  <td class="num {% if row.frac_low_alpha > 0.5 %}warn{% endif %}">
    {{ "%.0f"|format(row.frac_low_alpha * 100) }}%
  </td>
  <td class="num">{{ "%.0f"|format(row.strand_pos_frac * 100) }}%</td>
</tr>
{% endfor %}
</tbody>
</table>
</div>

{% if cooccurrence_b64 %}
<h2>Motif Co-occurrence</h2>
<p style="color:#777;font-size:0.85em;margin:0.3em 0 0.6em;">
  Entry (i, j) = cosine-normalised sequence co-occurrence between motif i and motif j.
</p>
<img class="heatmap" src="data:image/png;base64,{{ cooccurrence_b64 }}" alt="Co-occurrence heatmap">
{% endif %}

<h2>Per-Motif Detail</h2>
{% for motif in motif_details %}
<div class="motif-section" id="motif-{{ motif.name }}">
  <h2 style="margin-top:0;border-bottom:none;"><code>{{ motif.name }}</code></h2>
  <p class="motif-stats">
    <span class="hs">{{ motif.hit_count }} hits</span>
    {% if motif.seqlet_count > 0 %}
      / {{ motif.seqlet_count }} seqlets
      &nbsp;&mdash;&nbsp; <span class="hs">{{ motif.hs_ratio_str }}</span>
    {% endif %}
    {% if motif.seqlet_recall_str != "—" %}
      &nbsp;|&nbsp; recall = <span class="hs">{{ motif.seqlet_recall_str }}</span>
      (strand {{ motif.strand_recall_str }})
    {% endif %}
    {% if motif.cwm_cos_proj_str != "—" %}
      &nbsp;|&nbsp; CWM sim = <span class="hs">{{ motif.cwm_cos_proj_str }}</span>
    {% endif %}
    &nbsp;|&nbsp; {{ "%.2f"|format(motif.hits_per_seq) }} hits/seq
    &nbsp;|&nbsp; mean α = {{ "%.3f"|format(motif.mean_alpha) }}
    &nbsp;|&nbsp; + strand = {{ "%.0f"|format(motif.strand_pos_frac * 100) }}%
  </p>

  <div class="cwm-grid">
    <div>
      <h3>TF-MoDISco CWM (FC)</h3>
      <img
        class="logo"
        src="data:image/svg+xml;base64,{{ motif.logo_b64 }}"
        alt="{{ motif.name }} modisco FC"
      >
    </div>
    <div>
      <h3>TF-MoDISco CWM (RC)</h3>
      <img
        class="logo"
        src="data:image/svg+xml;base64,{{ motif.logo_rc_b64 }}"
        alt="{{ motif.name }} modisco RC"
      >
    </div>
    {% if motif.hit_logo_b64 %}
    <div>
      <h3>Empirical Hit CWM (FC)</h3>
      <img
        class="logo"
        src="data:image/svg+xml;base64,{{ motif.hit_logo_b64 }}"
        alt="{{ motif.name }} hit FC"
      >
    </div>
    <div>
      <h3>Empirical Hit CWM (RC)</h3>
      <img
        class="logo"
        src="data:image/svg+xml;base64,{{ motif.hit_logo_rc_b64 }}"
        alt="{{ motif.name }} hit RC"
      >
    </div>
    {% endif %}
  </div>

  <div class="motif-grid">
    {% if motif.metaplot_b64 %}
    <div>
      <h3>Hit-Centered Signal Metaplot</h3>
      <img
        class="metaplot"
        src="data:image/svg+xml;base64,{{ motif.metaplot_b64 }}"
        alt="{{ motif.name }} signal metaplot"
      >
    </div>
    {% endif %}
    <div>
      <h3>Alpha distribution</h3>
      <img
        class="hist"
        src="data:image/svg+xml;base64,{{ motif.alpha_hist_b64 }}"
        alt="alpha distribution"
      >
    </div>
    <div>
      <h3>Hits per sequence</h3>
      <img
        class="hist"
        src="data:image/svg+xml;base64,{{ motif.hits_per_seq_hist_b64 }}"
        alt="hits per sequence"
      >
    </div>
  </div>
</div>
{% endfor %}

</body>
</html>
"""


# ── Public API ────────────────────────────────────────────────────────────────


def _peak_rss_mb() -> float:
    """Return the current process peak RSS in MiB."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def write_report(
    annotations_path: str | Path,
    motifs_path: str | Path,
    output_path: str | Path,
    pattern_groups: tuple[str, ...] = ("pos_patterns", "neg_patterns"),
    n_seqs_total: int | None = None,
    *,
    attr_path: str | Path | None = None,
    ohe_path: str | Path | None = None,
    indices: np.ndarray | None = None,
    max_sequences: int | None = None,
    crop_width: int | None = None,
    decode_cwm_trim_threshold: float = 0.3,
    signal_bw: str | Path | None = None,
    signal_plus_bw: str | Path | None = None,
    signal_minus_bw: str | Path | None = None,
    signal_npz: str | Path | None = None,
    signal_npz_key: str | None = None,
    regions_npz: str | Path | None = None,
    regions_bed: str | Path | None = None,
    region_width: int | None = None,
    crop_offset: int | None = None,
    metaplot_flank: int = 100,
    metaplot_max_hits: int = 5000,
    signal_label: str | None = None,
    tsv_dir: str | Path | None = None,
    n_jobs: int = 4,
    verbose: bool = False,
) -> None:
    """Generate a self-contained Fi-NeMo-style HTML QC report from hmmmph annotations.

    Parameters
    ----------
    annotations_path:
        TSV (or ``.tsv.gz``) file produced by ``hmmmph annotate``.
    motifs_path:
        TF-MoDISco HDF5 file used during annotation.
    output_path:
        Destination ``.html`` file (created or overwritten).
    pattern_groups:
        HDF5 groups to load motifs from.
    n_seqs_total:
        Optional total number of input sequences evaluated (including 0-hit sequences).
    attr_path, ohe_path:
        Optional attribution and OHE ``.npz`` files. When both are provided, enables
        full Fi-NeMo-style QC metrics (seqlet recall, strand recall, projected &
        hypothetical R^2, empirical Hit CWMs, and Hit-vs-Seqlet CWM cosine similarity).
    indices, max_sequences, crop_width:
        Optional slicing / central cropping applied to *attr_path*, *ohe_path*, and
        *signal_npz* (e.g. ``crop_width=1000`` for 2114 bp regions).
    decode_cwm_trim_threshold:
        CWM support threshold used when aligning TF-MoDISco seqlets and empirical Hit
        CWMs to trimmed motif cores (default ``0.3``).
    signal_bw:
        Optional unstranded BigWig path (e.g. ATAC-seq, DNase-seq, ChIP-seq).
    signal_plus_bw, signal_minus_bw:
        Optional stranded BigWig pair (e.g. PRO-cap, PRO-seq, GRO-cap).
    signal_npz:
        Optional pre-extracted signal ``.npz`` array of shape ``(n, N)`` / ``(n, 1, N)``
        (unstranded) or ``(n, 2, N)`` (stranded: ch 0 = ``+``, ch 1 = ``-``).
    regions_npz, regions_bed, region_width:
        Genomic ``(chr, start)`` region anchors required for BigWig metaplots.
    crop_offset:
        Optional base-pair offset added to sequence-relative hit coordinates when
        mapping onto genomic regions. Auto-inferred from *attr_path* and *crop_width*
        when omitted.
    metaplot_flank:
        Half-width (bp) around each hit center for metaplots (default ``100``).
    metaplot_max_hits:
        Maximum hits sampled per motif for metaplot computation (default ``5000``).
    signal_label:
        Y-axis label for signal metaplots.
    tsv_dir:
        Optional output directory for companion ``motif_report.tsv`` and
        ``motif_occurrences.tsv`` files.
    """
    t_total = time.perf_counter()
    t0 = time.perf_counter()
    # ── parse annotations TSV ─────────────────────────────────────────────────
    hits_by_seq = load_annotations(annotations_path)

    alphas_by_motif: dict[str, list[float]] = defaultdict(list)
    strands_pos_by_motif: dict[str, int] = defaultdict(int)
    seqs_by_motif: dict[str, set[str]] = defaultdict(set)
    hits_per_seq_by_motif: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    total_hits_per_seq_map: dict[str, int] = defaultdict(int)
    decoded_len_by_motif: dict[str, int] = {}
    all_seq_ids: set[str] = set()

    for seq_id, anns in hits_by_seq.items():
        if not anns:
            continue
        all_seq_ids.add(seq_id)
        total_hits_per_seq_map[seq_id] += len(anns)
        for ann in anns:
            alphas_by_motif[ann.motif_name].append(ann.alpha)
            if ann.strand == "+":
                strands_pos_by_motif[ann.motif_name] += 1
            seqs_by_motif[ann.motif_name].add(seq_id)
            hits_per_seq_by_motif[ann.motif_name][seq_id] += 1
            if ann.motif_name not in decoded_len_by_motif:
                decoded_len_by_motif[ann.motif_name] = ann.end - ann.start
    if verbose:
        n_hits = sum(len(v) for v in alphas_by_motif.values())
        print(
            f"  [report] parsed {n_hits} hits across {len(all_seq_ids)} seqs "
            f"[{time.perf_counter() - t0:.2f}s, peak RSS {_peak_rss_mb():.1f} MiB]",
            flush=True,
        )

    # ── optional full attribution & seqlet QC evaluation ──────────────────────
    eval_report: EvalReport | None = None
    empirical_hit_cwms: dict[str, np.ndarray] = {}
    eval_seq_ids: list[str] | None = None
    inferred_crop_offset = 0

    t0 = time.perf_counter()
    motifs_raw = load_motifs(motifs_path, pattern_groups=pattern_groups)
    seqlet_counts = load_seqlet_counts(motifs_path, pattern_groups=pattern_groups)
    contrib_scores = load_contrib_scores(motifs_path, pattern_groups=pattern_groups)
    if verbose:
        print(
            f"  [report] loaded {len(motifs_raw)} motifs from {motifs_path} "
            f"[{time.perf_counter() - t0:.2f}s, peak RSS {_peak_rss_mb():.1f} MiB]",
            flush=True,
        )

    if (attr_path is None) != (ohe_path is None):
        raise ValueError("Provide both --attr and --ohe together for attribution QC")

    trimmed_motifs = motifs_raw
    trim_spans: dict[str, tuple[int, int]] | None = None
    if attr_path is not None and ohe_path is not None:
        t0 = time.perf_counter()
        if crop_width is not None:
            full_len = peek_npz_seq_len(attr_path)
            inferred_crop_offset = (full_len - crop_width) // 2
        attr_batch = load_attribution_batch(
            attr_path,
            ohe_path,
            indices=indices,
            max_examples=max_sequences,
            crop_width=crop_width,
            warn_projected=False,
        )
        if verbose:
            print(
                f"  [report] loaded {attr_batch.n_sequences} attr maps "
                f"[{time.perf_counter() - t0:.2f}s, peak RSS {_peak_rss_mb():.1f} MiB]",
                flush=True,
            )
        eval_seq_ids = list(attr_batch.sequence_ids or [])
        if n_seqs_total is None:
            n_seqs_total = attr_batch.n_sequences

        t0 = time.perf_counter()
        if decode_cwm_trim_threshold > 0.0:
            trimmed_motifs, trim_spans, _ = trim_motifs_by_contrib_scores(
                motifs_path,
                motifs_raw,
                threshold=decode_cwm_trim_threshold,
                pattern_groups=pattern_groups,
            )
        seqlets = load_seqlet_intervals(
            motifs_path,
            pattern_groups=pattern_groups,
            trim_spans=trim_spans,
            allowed_seq_ids=set(eval_seq_ids),
        )
        # Filter seqlet_counts to the evaluated sequence subset when subsetted
        if seqlets:
            sub_counts: dict[str, int] = defaultdict(int)
            for sq in seqlets:
                sub_counts[sq.motif_name] += 1
            seqlet_counts = dict(sub_counts)

        eval_report = evaluate_annotations(
            hits_by_seq,
            attr_batch,
            trimmed_motifs,
            seqlets,
            sequence_ids=eval_seq_ids,
            refit_alpha=True,
        )
        empirical_hit_cwms = eval_report.cwm_similarity.empirical_hit_cwms_proj or {}
        del attr_batch
        if verbose:
            print(
                f"  [report] evaluated QC & empirical Hit CWMs ({len(seqlets)} seqlets) "
                f"[{time.perf_counter() - t0:.2f}s, peak RSS {_peak_rss_mb():.1f} MiB]",
                flush=True,
            )

    # ── optional hit-centered signal metaplots ────────────────────────────────
    t0 = time.perf_counter()
    metaplots: dict[str, MotifMetaplot] = {}
    has_bw = signal_bw is not None or signal_plus_bw is not None or signal_minus_bw is not None
    if has_bw and signal_npz is not None:
        raise ValueError("Provide either BigWig signal inputs or --signal-npz, not both")

    resolved_crop_offset = crop_offset if crop_offset is not None else inferred_crop_offset
    if signal_npz is not None:
        sig_arr, is_stranded = load_signal_npz(
            signal_npz,
            key=signal_npz_key,
            indices=indices,
            max_examples=max_sequences,
            crop_width=crop_width,
        )
        sig_seq_ids = (
            eval_seq_ids
            if eval_seq_ids is not None and len(eval_seq_ids) == sig_arr.shape[0]
            else [
                str(int(indices[i])) if indices is not None else str(i)
                for i in range(sig_arr.shape[0])
            ]
        )
        if n_seqs_total is None:
            n_seqs_total = sig_arr.shape[0]
        metaplots = compute_metaplots_from_array(
            hits_by_seq,
            sig_arr,
            stranded=is_stranded,
            sequence_ids=sig_seq_ids,
            flank=metaplot_flank,
            max_hits_per_motif=metaplot_max_hits,
        )
    elif has_bw:
        if regions_npz is not None:
            reg_intervals = load_region_intervals(regions_npz)
        elif regions_bed is not None:
            reg_intervals = load_region_intervals_bed(regions_bed, region_width=region_width)
        else:
            raise ValueError(
                "BigWig metaplots require genomic region anchors via --regions-npz or --regions-bed"
            )
        metaplots = compute_metaplots_from_bigwigs(
            hits_by_seq,
            reg_intervals,
            signal_bw=signal_bw,
            signal_plus_bw=signal_plus_bw,
            signal_minus_bw=signal_minus_bw,
            crop_offset=resolved_crop_offset,
            flank=metaplot_flank,
            max_hits_per_motif=metaplot_max_hits,
            n_jobs=n_jobs,
        )
    if verbose and (signal_npz is not None or has_bw):
        total_mp_hits = sum(mp.n_hits_used for mp in metaplots.values())
        print(
            f"  [report] computed {len(metaplots)} metaplots ({total_mp_hits} sampled hits) "
            f"[{time.perf_counter() - t0:.2f}s, peak RSS {_peak_rss_mb():.1f} MiB]",
            flush=True,
        )

    t_plots = time.perf_counter()

    has_metaplots = bool(metaplots)
    any_mp = next(iter(metaplots.values()), None)
    metaplot_stranded = any_mp.stranded if any_mp is not None else False
    metaplot_mode_label = "Stranded" if metaplot_stranded else "Unstranded"
    resolved_signal_label = signal_label or (
        "Mean signal (+ sense / − antisense)" if metaplot_stranded else "Mean signal"
    )

    # ── aggregate overview counts ─────────────────────────────────────────────
    n_seqs_annotated = len(all_seq_ids)
    total_seqs = n_seqs_total if n_seqs_total is not None else n_seqs_annotated
    total_annotations = sum(len(v) for v in alphas_by_motif.values())
    annotations_per_seq = total_annotations / total_seqs if total_seqs else 0.0
    total_seqlets = sum(seqlet_counts.values())
    overall_hits_per_seqlet = total_annotations / total_seqlets if total_seqlets else 0.0

    # ── render per-motif SVG plots (fast inline vector SVGs, zero worker spawn)
    rendered_plots: dict[str, tuple[str, str, str, str]] = {}
    for m in motifs_raw:
        mp = metaplots.get(m.name)
        mp_thumb = (
            _metaplot_b64(mp, signal_label=resolved_signal_label, thumbnail=True)
            if mp is not None
            else ""
        )
        mp_full = (
            _metaplot_b64(mp, signal_label=resolved_signal_label, thumbnail=False)
            if mp is not None
            else ""
        )
        alpha_h = _alpha_hist_b64(np.array(alphas_by_motif.get(m.name, []), dtype=np.float64))
        hps_h = _hits_per_seq_hist_b64(list(hits_per_seq_by_motif.get(m.name, {}).values()))
        rendered_plots[m.name] = (mp_thumb, mp_full, alpha_h, hps_h)

    # ── summary table rows ────────────────────────────────────────────────────
    per_motif_eval_map = (
        {pm.motif_name: pm for pm in eval_report.per_motif} if eval_report is not None else {}
    )
    trimmed_by_name = {m.name: m for m in trimmed_motifs}

    summary_rows = []
    for m in motifs_raw:
        alphas = np.array(alphas_by_motif.get(m.name, []))
        hit_count = len(alphas)
        seq_count = len(seqs_by_motif.get(m.name, set()))
        n_seqlets = seqlet_counts.get(m.name, 0)
        hits_per_seq = hit_count / total_seqs if total_seqs else 0.0
        strand_pos_frac = strands_pos_by_motif.get(m.name, 0) / hit_count if hit_count else 0.0

        if n_seqlets > 0:
            hs_ratio = hit_count / n_seqlets
            hs_ratio_str = f"{hs_ratio:.1f}×"
            hs_ratio_flag = hs_ratio > 20.0
        else:
            hs_ratio = 0.0
            hs_ratio_str = "—"
            hs_ratio_flag = False

        alpha_p25 = float(np.percentile(alphas, 25)) if hit_count else 0.0
        alpha_p75 = float(np.percentile(alphas, 75)) if hit_count else 0.0
        frac_low_alpha = float((alphas < 0.5).mean()) if hit_count else 0.0

        # Choose CWM to display: trimmed core when eval is active so it aligns 1:1 with Hit CWM
        if eval_report is not None and m.name in trimmed_by_name:
            modisco_cwm = trimmed_by_name[m.name].cwm_contrib
            logo_b64 = _logo_b64(modisco_cwm, trim=False)
            logo_rc_b64 = _logo_b64(modisco_cwm[::-1, ::-1], trim=False)
        else:
            modisco_cwm = contrib_scores.get(m.name, m.mean_hyp_contrib)
            logo_b64 = _logo_b64(modisco_cwm, trim=True)
            logo_rc_b64 = _logo_b64(modisco_cwm[::-1, ::-1], trim=True)

        hit_cwm = empirical_hit_cwms.get(m.name)
        hit_logo_b64 = _logo_b64(hit_cwm, trim=False) if hit_cwm is not None else ""
        hit_logo_rc_b64 = _logo_b64(hit_cwm[::-1, ::-1], trim=False) if hit_cwm is not None else ""

        pm = per_motif_eval_map.get(m.name)
        seq_rec = pm.seqlet_recall if pm is not None else None
        str_rec = pm.strand_recall if pm is not None else None
        any_rec = pm.any_motif_recall if pm is not None else None
        med_off = pm.median_center_offset if pm is not None else None
        cwm_p = pm.cwm_cos_proj if pm is not None else None
        cwm_h = pm.cwm_cos_hyp if pm is not None else None

        mp = metaplots.get(m.name)
        mp_thumb_b64, mp_full_b64, _, _ = rendered_plots[m.name]

        default_len = (
            trimmed_by_name[m.name].length if m.name in trimmed_by_name else m.length
        )
        summary_rows.append(
            dict(
                name=m.name,
                motif_length=decoded_len_by_motif.get(m.name, default_len),
                logo_b64=logo_b64,
                logo_rc_b64=logo_rc_b64,
                hit_logo_b64=hit_logo_b64,
                hit_logo_rc_b64=hit_logo_rc_b64,
                metaplot_thumb_b64=mp_thumb_b64,
                metaplot_b64=mp_full_b64,
                metaplot_hits_used=mp.n_hits_used if mp is not None else 0,
                hit_count=hit_count,
                seqlet_count=n_seqlets,
                hs_ratio=hs_ratio,
                hs_ratio_str=hs_ratio_str,
                hs_ratio_flag=hs_ratio_flag,
                hits_per_seq=hits_per_seq,
                seq_count=seq_count,
                seq_pct=f"{100 * seq_count / total_seqs:.1f}" if total_seqs else "0.0",
                mean_alpha=float(alphas.mean()) if hit_count else 0.0,
                median_alpha=float(np.median(alphas)) if hit_count else 0.0,
                alpha_p25=alpha_p25,
                alpha_p75=alpha_p75,
                frac_low_alpha=frac_low_alpha,
                strand_pos_frac=strand_pos_frac,
                seqlet_recall=seq_rec,
                strand_recall=str_rec,
                any_motif_recall=any_rec,
                median_center_offset=med_off,
                cwm_cos_proj=cwm_p,
                cwm_cos_hyp=cwm_h,
                seqlet_recall_str=_fmt_opt(seq_rec, "{:.1%}"),
                strand_recall_str=_fmt_opt(str_rec, "{:.1%}"),
                cwm_cos_proj_str=_fmt_opt(cwm_p, "{:.3f}"),
                cwm_cos_hyp_str=_fmt_opt(cwm_h, "{:.3f}"),
                cwm_low_flag=(cwm_p is not None and not np.isnan(cwm_p) and cwm_p < 0.85),
                cwm_high_flag=(cwm_p is not None and not np.isnan(cwm_p) and cwm_p >= 0.95),
            )
        )

    summary_rows.sort(key=lambda r: r["hit_count"], reverse=True)

    # ── global diagnostic plots ───────────────────────────────────────────────
    scatter_b64 = ""
    if total_seqlets > 0:
        scatter_b64 = _hit_vs_seqlet_scatter_b64(
            [r["name"] for r in summary_rows],
            [r["hit_count"] for r in summary_rows],
            [r["seqlet_count"] for r in summary_rows],
        )

    # Genome-wide hit density (include zero-hit sequences if total_seqs > n_seqs_annotated)
    density_counts = list(total_hits_per_seq_map.values())
    if total_seqs > len(density_counts):
        density_counts.extend([0] * (total_seqs - len(density_counts)))
    hit_density_b64 = _hit_density_hist_b64(density_counts) if density_counts else ""

    qc_scatter_b64 = _qc_recall_vs_cwm_scatter_b64(summary_rows) if eval_report is not None else ""

    # ── co-occurrence matrix ──────────────────────────────────────────────────
    cooccurrence_b64 = ""
    motif_names = [m.name for m in motifs_raw]
    n = len(motifs_raw)
    if n >= 2:
        name_to_idx = {name: i for i, name in enumerate(motif_names)}
        matrix = np.zeros((n, n), dtype=int)
        for seq_id in all_seq_ids:
            present = [
                name_to_idx[name]
                for name in motif_names
                if seq_id in seqs_by_motif.get(name, set())
            ]
            for i in present:
                matrix[i, i] += 1
            for a in range(len(present)):
                for b in range(a + 1, len(present)):
                    matrix[present[a], present[b]] += 1
                    matrix[present[b], present[a]] += 1
        cooccurrence_b64 = _cooccurrence_b64(matrix, motif_names)

    # ── per-motif detail cards ────────────────────────────────────────────────
    motif_details = []
    for row in summary_rows:
        mname = row["name"]
        _, _, alpha_h_b64, hps_h_b64 = rendered_plots[mname]
        motif_details.append(
            dict(
                name=mname,
                logo_b64=row["logo_b64"],
                logo_rc_b64=row["logo_rc_b64"],
                hit_logo_b64=row["hit_logo_b64"],
                hit_logo_rc_b64=row["hit_logo_rc_b64"],
                metaplot_b64=row["metaplot_b64"],
                hit_count=row["hit_count"],
                seqlet_count=row["seqlet_count"],
                hs_ratio_str=row["hs_ratio_str"],
                hits_per_seq=row["hits_per_seq"],
                mean_alpha=row["mean_alpha"],
                strand_pos_frac=row["strand_pos_frac"],
                seqlet_recall_str=row["seqlet_recall_str"],
                strand_recall_str=row["strand_recall_str"],
                cwm_cos_proj_str=row["cwm_cos_proj_str"],
                alpha_hist_b64=alpha_h_b64,
                hits_per_seq_hist_b64=hps_h_b64,
            )
        )

    if verbose:
        print(
            f"  [report] rendered {len(motif_details)} motif cards & global plots "
            f"[{time.perf_counter() - t_plots:.2f}s, peak RSS {_peak_rss_mb():.1f} MiB]",
            flush=True,
        )

    # ── optional companion TSVs ───────────────────────────────────────────────
    if tsv_dir is not None:
        t0 = time.perf_counter()
        ordered_seq_ids = (
            eval_seq_ids if eval_seq_ids is not None else sorted(all_seq_ids)
        )
        _write_companion_tsvs(
            Path(tsv_dir),
            summary_rows,
            motif_names,
            hits_per_seq_by_motif,
            ordered_seq_ids,
        )
        if verbose:
            print(
                f"  [report] wrote companion TSVs to {tsv_dir} "
                f"[{time.perf_counter() - t0:.2f}s, peak RSS {_peak_rss_mb():.1f} MiB]",
                flush=True,
            )

    # ── overview eval summary dict ────────────────────────────────────────────
    eval_summary = None
    if eval_report is not None:
        sr = eval_report.seqlet_recall
        rc = eval_report.reconstruction
        cs = eval_report.cwm_similarity
        fr = eval_report.fragmentation
        eval_summary = dict(
            seqlet_recall_str=_fmt_opt(sr.recall, "{:.1%}"),
            strand_recall_str=_fmt_opt(sr.strand_recall, "{:.1%}"),
            any_recall_str=_fmt_opt(sr.any_motif_recall, "{:.1%}"),
            offset_str=_fmt_opt(sr.median_center_offset, "{:.1f}"),
            r2_proj_str=_fmt_opt(rc.global_r2_proj, "{:.3f}"),
            med_r2_proj_str=_fmt_opt(rc.median_seq_r2_proj, "{:.3f}"),
            r2_hyp_str=_fmt_opt(rc.global_r2_hyp, "{:.3f}"),
            cwm_proj_str=_fmt_opt(cs.weighted_cos_proj, "{:.3f}"),
            cwm_macro_str=_fmt_opt(cs.macro_cos_proj, "{:.3f}"),
            cwm_hyp_str=_fmt_opt(cs.weighted_cos_hyp, "{:.3f}"),
            overlap_str=_fmt_opt(fr.frac_hits_overlapping, "{:.1%}"),
        )

    # ── render HTML ───────────────────────────────────────────────────────────
    html = Template(_TEMPLATE).render(
        date=_date.today().isoformat(),
        n_motifs=n,
        n_seqs_total=total_seqs,
        total_annotations=total_annotations,
        n_seqs_annotated=n_seqs_annotated,
        annotations_per_seq=annotations_per_seq,
        total_seqlets=total_seqlets,
        overall_hits_per_seqlet=overall_hits_per_seqlet,
        has_eval=(eval_report is not None),
        eval_summary=eval_summary,
        has_metaplots=has_metaplots,
        metaplot_mode_label=metaplot_mode_label,
        metaplot_flank=metaplot_flank,
        scatter_b64=scatter_b64,
        hit_density_b64=hit_density_b64,
        qc_scatter_b64=qc_scatter_b64,
        summary_rows=summary_rows,
        cooccurrence_b64=cooccurrence_b64,
        motif_details=motif_details,
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        fh.write(html)
    if verbose:
        print(
            f"  [report] total {time.perf_counter() - t_total:.2f}s, "
            f"peak RSS {_peak_rss_mb():.1f} MiB",
            flush=True,
        )

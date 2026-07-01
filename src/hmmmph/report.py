"""HTML report generation from hmmmph annotation results."""

from __future__ import annotations

import base64
import io
import json
from collections import defaultdict
from datetime import date as _date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from jinja2 import Template
from matplotlib.font_manager import FontProperties
from matplotlib.patheffects import AbstractPathEffect
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

from hmmmph.io import load_contrib_scores, load_motifs, load_seqlet_counts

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


# ── Figure → base64 PNG ───────────────────────────────────────────────────────


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


# ── Individual plot builders ──────────────────────────────────────────────────


def _logo_b64(cwm: np.ndarray, height_inches: float = 1.5) -> str:
    cwm_trimmed = _trim_cwm(cwm)
    L = cwm_trimmed.shape[1]
    fig, ax = plt.subplots(figsize=(max(L * 0.35, 2), height_inches))
    _render_logo(ax, cwm_trimmed)
    fig.tight_layout(pad=0.2)
    return _fig_to_b64(fig)


def _alpha_hist_b64(alphas: np.ndarray) -> str:
    fig, ax = plt.subplots(figsize=(4, 2.2))
    if len(alphas) > 0:
        ax.hist(
            alphas,
            bins=min(50, max(5, len(alphas) // 5)),
            color="#4C8BB5",
            edgecolor="white",
            linewidth=0.5,
        )
    ax.set_xlabel("α", fontsize=9)
    ax.set_ylabel("Count", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.4)
    return _fig_to_b64(fig)


def _hits_per_seq_hist_b64(counts: list[int]) -> str:
    """Histogram of per-sequence hit counts for a single motif."""
    fig, ax = plt.subplots(figsize=(4, 2.2))
    if counts:
        arr = np.array(counts)
        max_val = int(arr.max())
        bins = min(max_val + 1, 30)
        ax.hist(arr, bins=bins, color="#E87C53", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Hits per sequence", fontsize=9)
    ax.set_ylabel("Sequences", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.4)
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

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(x + 1, y + 1, c=colors, alpha=0.75, s=35, zorder=3)

    all_vals = np.concatenate([x[x > 0], y[y > 0]])
    if len(all_vals) == 0:
        all_vals = np.array([1.0])
    lim_lo = max(0.5, all_vals.min() * 0.5)
    lim_hi = all_vals.max() * 3
    ref = np.array([lim_lo, lim_hi])
    ax.plot(ref, ref, "k--", linewidth=0.8, label="1:1", zorder=2)
    ax.plot(ref, ref * 10, "--", color="#aaa", linewidth=0.6, label="10:1", zorder=2)
    ax.plot(ref, ref * 0.1, "--", color="#aaa", linewidth=0.6, label="0.1:1", zorder=2)

    # Label a few outliers (top 5 by |log ratio|)
    with_seqlets = [(i, n) for i, n in enumerate(names) if x[i] > 0]
    if with_seqlets:
        ratios = [abs(np.log10((y[i] + 1) / (x[i] + 1))) for i, _ in with_seqlets]
        top = sorted(zip(ratios, with_seqlets), reverse=True)[:5]
        for _, (i, n) in top:
            ax.annotate(
                _abbrev(n),
                (x[i] + 1, y[i] + 1),
                fontsize=6,
                xytext=(4, 2),
                textcoords="offset points",
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_xlabel("TFModisco seqlets", fontsize=9)
    ax.set_ylabel("hmmmph hits", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # Legend patch for pos/neg
    from matplotlib.patches import Patch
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
    """pos_pattern_0 → +/0, neg_pattern_1 → -/1."""
    try:
        parts = name.rsplit("_", 1)
        num = parts[-1]
        sign = "+" if "pos" in parts[0] else "-"
        return f"{sign}/{num}"
    except (ValueError, IndexError):
        return name


# ── HTML template ─────────────────────────────────────────────────────────────

_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>hmmmph Report</title>
<style>
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
       max-width: 1400px; margin: 0 auto; padding: 24px; color: #222; }
h1 { border-bottom: 2px solid #333; padding-bottom: 0.3em; margin-bottom: 0.2em; }
h2 { color: #333; margin-top: 2.2em; border-bottom: 1px solid #ddd; padding-bottom: 0.2em; }
h3 { color: #555; font-size: 0.9em; margin: 0.8em 0 0.3em; font-weight: 600; }
.meta { color: #888; font-size: 0.88em; margin-bottom: 2em; }
.cards { display: flex; gap: 1em; flex-wrap: wrap; margin: 1em 0 2em; }
.card { background: #f6f6f6; border-radius: 6px; padding: 1em 1.6em; min-width: 170px; }
.card .val { font-size: 2em; font-weight: 700; color: #222; }
.card .lbl { font-size: 0.82em; color: #888; margin-top: 0.2em; }
table { border-collapse: collapse; width: 100%; font-size: 0.85em; margin-top: 0.5em; }
th { background: #f0f0f0; text-align: left; padding: 7px 9px;
     font-weight: 600; border-bottom: 2px solid #ccc; white-space: nowrap; }
td { padding: 5px 9px; border-bottom: 1px solid #eee; vertical-align: middle; }
tr:hover td { background: #fafafa; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
td.warn { color: #c0392b; font-weight: 600; }
img.thumb { height: 38px; display: block; }
img.logo { max-width: 100%; display: block; margin: 0.4em 0; }
img.hist { max-width: 380px; display: block; }
img.heatmap { max-width: 580px; display: block; margin: 1em 0; }
img.scatter { max-width: 520px; display: block; margin: 1em 0; }
.motif-section { margin: 2em 0; padding-top: 1.6em; }
.motif-stats { font-size: 0.88em; color: #555; margin: 0.3em 0 0.8em; }
.motif-stats .hs { font-weight: 600; }
.motif-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 2em; margin-top: 0.8em; }
@media (max-width: 700px) { .motif-grid { grid-template-columns: 1fr; } }
code { background: #f0f0f0; padding: 1px 5px; border-radius: 3px; font-size: 0.9em; }
</style>
</head>
<body>

<h1>hmmmph Annotation Report</h1>
<p class="meta">
  Generated {{ date }}
  &nbsp;|&nbsp; {{ n_motifs }} motifs
  &nbsp;|&nbsp; {{ n_seqs_total }} sequences
  {% if run_dir %}
  &nbsp;|&nbsp; run directory: <code>{{ run_dir }}</code>
  {% endif %}
</p>

<h2>Overview</h2>
<div class="cards">
  <div class="card">
    <div class="val">{{ total_annotations }}</div>
    <div class="lbl">Total annotations</div>
  </div>
  <div class="card">
    <div class="val">{{ n_seqs_annotated }}</div>
    <div class="lbl">Sequences with ≥1 hit</div>
  </div>
  <div class="card">
    <div class="val">{{ "%.2f"|format(annotations_per_seq) }}</div>
    <div class="lbl">Annotations / sequence</div>
  </div>
  {% if total_seqlets > 0 %}
  <div class="card">
    <div class="val">{{ total_seqlets }}</div>
    <div class="lbl">TFModisco seqlets</div>
  </div>
  <div class="card">
    <div class="val">{{ "%.1f"|format(overall_hits_per_seqlet) }}×</div>
    <div class="lbl">Hits / seqlets (overall)</div>
  </div>
  {% endif %}
</div>

{% if scatter_b64 %}
<h2>Hit vs. Seqlet Counts</h2>
<p style="color:#888;font-size:0.85em;margin:0.3em 0 0.6em;">
  Each point is one motif. Points above the 1:1 line are over-called; points below are under-called.
  Blue = pos patterns, orange = neg patterns.
</p>
<img class="scatter" src="data:image/png;base64,{{ scatter_b64 }}" alt="Hit vs seqlet scatter">
{% endif %}

{% if run_files %}
<h2>Run Outputs</h2>
<table>
<thead><tr><th>File</th><th>Status</th></tr></thead>
<tbody>
{% for item in run_files %}
<tr><td><code>{{ item.name }}</code></td><td>{{ item.status }}</td></tr>
{% endfor %}
</tbody>
</table>
{% endif %}

<h2>Motif Summary</h2>
<p style="color:#888;font-size:0.85em;margin:0.3em 0 0.6em;">Sorted by hit count (descending).</p>
<table>
<thead><tr>
  <th>Motif</th>
  <th>CWM</th>
  <th>L</th>
  <th>Hits</th>
  <th>Seqlets</th>
  <th>Hits/seqlets</th>
  <th>Hits/seq</th>
  <th>Seqs w/ hit</th>
  <th>Mean α</th>
  <th>Median α</th>
  <th>α p25</th>
  <th>α p75</th>
  <th>% α&lt;0.5</th>
</tr></thead>
<tbody>
{% for row in summary_rows %}
<tr>
  <td><code>{{ row.name }}</code></td>
  <td><img class="thumb" src="data:image/png;base64,{{ row.logo_b64 }}" alt="{{ row.name }}"></td>
  <td class="num">{{ row.motif_length }}</td>
  <td class="num">{{ row.hit_count }}</td>
  <td class="num">{{ row.seqlet_count if row.seqlet_count > 0 else "—" }}</td>
  <td class="num {% if row.hs_ratio_flag %}warn{% endif %}">
    {{ row.hs_ratio_str }}
  </td>
  <td class="num">{{ "%.2f"|format(row.hits_per_seq) }}</td>
  <td class="num">{{ row.seq_count }} ({{ row.seq_pct }}%)</td>
  <td class="num">{{ "%.3f"|format(row.mean_alpha) }}</td>
  <td class="num">{{ "%.3f"|format(row.median_alpha) }}</td>
  <td class="num">{{ "%.3f"|format(row.alpha_p25) }}</td>
  <td class="num">{{ "%.3f"|format(row.alpha_p75) }}</td>
  <td class="num {% if row.frac_low_alpha > 0.5 %}warn{% endif %}">
    {{ "%.0f"|format(row.frac_low_alpha * 100) }}%
  </td>
</tr>
{% endfor %}
</tbody>
</table>

{% if cooccurrence_b64 %}
<h2>Motif Co-occurrence</h2>
<p style="color:#888;font-size:0.85em;margin:0.3em 0 0.6em;">
  Entry (i, j) = fraction of sequences containing motif i that also contain motif j
  (normalised by geometric mean of individual hit counts).
</p>
<img class="heatmap" src="data:image/png;base64,{{ cooccurrence_b64 }}" alt="Co-occurrence heatmap">
{% endif %}

<h2>Per-Motif Detail</h2>
{% for motif in motif_details %}
<div class="motif-section">
  <h2 style="margin-top:0"><code>{{ motif.name }}</code></h2>
  <p class="motif-stats">
    <span class="hs">{{ motif.hit_count }} hits</span>
    {% if motif.seqlet_count > 0 %}
      / {{ motif.seqlet_count }} seqlets
      &nbsp;&mdash;&nbsp; <span class="hs">{{ motif.hs_ratio_str }}</span>
    {% endif %}
    &nbsp;|&nbsp; {{ "%.2f"|format(motif.hits_per_seq) }} hits/seq
    &nbsp;|&nbsp; mean α = {{ "%.3f"|format(motif.mean_alpha) }}
  </p>
  <h3>Contribution weight matrix</h3>
  <img
    class="logo"
    src="data:image/png;base64,{{ motif.logo_b64 }}"
    alt="{{ motif.name }} CWM logo"
  >
  <div class="motif-grid">
    <div>
      <h3>Alpha distribution</h3>
      <img
        class="hist"
        src="data:image/png;base64,{{ motif.alpha_hist_b64 }}"
        alt="alpha distribution"
      >
    </div>
    <div>
      <h3>Hits per sequence</h3>
      <img
        class="hist"
        src="data:image/png;base64,{{ motif.hits_per_seq_hist_b64 }}"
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


def write_report(
    annotations_path: str | Path,
    motifs_path: str | Path,
    output_path: str | Path,
    pattern_groups: tuple[str, ...] = ("pos_patterns", "neg_patterns"),
    run_dir: str | Path | None = None,
    run_files: list[dict[str, str]] | None = None,
) -> None:
    """Generate a self-contained HTML report from hmmmph annotation results.

    Parameters
    ----------
    annotations_path:
        TSV file produced by ``hmmmph annotate``.
    motifs_path:
        TFModisco HDF5 file used during annotation.
    output_path:
        Destination ``.html`` file (created or overwritten).
    pattern_groups:
        HDF5 groups to load motif logos from.
    """
    # ── parse TSV ─────────────────────────────────────────────────────────────
    alphas_by_motif: dict[str, list[float]] = defaultdict(list)
    seqs_by_motif: dict[str, set[str]] = defaultdict(set)
    hits_per_seq_by_motif: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    all_seq_ids: set[str] = set()

    with open(annotations_path) as fh:
        fh.readline()  # skip header
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            seq_id, motif_name, _start, _end, alpha_str = parts[:5]
            all_seq_ids.add(seq_id)
            alphas_by_motif[motif_name].append(float(alpha_str))
            seqs_by_motif[motif_name].add(seq_id)
            hits_per_seq_by_motif[motif_name][seq_id] += 1

    n_seqs_total = len(all_seq_ids)
    seqs_annotated = set().union(*seqs_by_motif.values()) if seqs_by_motif else set()
    total_annotations = sum(len(v) for v in alphas_by_motif.values())
    annotations_per_seq = total_annotations / n_seqs_total if n_seqs_total else 0.0

    # ── load motifs and seqlet counts ─────────────────────────────────────────
    motifs = load_motifs(motifs_path, pattern_groups=pattern_groups)
    seqlet_counts = load_seqlet_counts(motifs_path, pattern_groups=pattern_groups)
    contrib_scores = load_contrib_scores(motifs_path, pattern_groups=pattern_groups)

    total_seqlets = sum(seqlet_counts.values())
    overall_hits_per_seqlet = total_annotations / total_seqlets if total_seqlets else 0.0

    # ── summary table rows ────────────────────────────────────────────────────
    summary_rows = []
    for m in motifs:
        alphas = np.array(alphas_by_motif.get(m.name, []))
        hit_count = len(alphas)
        seq_count = len(seqs_by_motif.get(m.name, set()))
        n_seqlets = seqlet_counts.get(m.name, 0)
        hits_per_seq = hit_count / n_seqs_total if n_seqs_total else 0.0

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

        summary_rows.append(
            dict(
                name=m.name,
                motif_length=m.length,
                logo_b64=_logo_b64(contrib_scores.get(m.name, m.mean_hyp_contrib)),
                hit_count=hit_count,
                seqlet_count=n_seqlets,
                hs_ratio=hs_ratio,
                hs_ratio_str=hs_ratio_str,
                hs_ratio_flag=hs_ratio_flag,
                hits_per_seq=hits_per_seq,
                seq_count=seq_count,
                seq_pct=f"{100 * seq_count / n_seqs_total:.1f}" if n_seqs_total else "0.0",
                mean_alpha=float(alphas.mean()) if hit_count else 0.0,
                median_alpha=float(np.median(alphas)) if hit_count else 0.0,
                alpha_p25=alpha_p25,
                alpha_p75=alpha_p75,
                frac_low_alpha=frac_low_alpha,
            )
        )

    # Sort by hit count descending
    summary_rows.sort(key=lambda r: r["hit_count"], reverse=True)

    # ── scatter plot ──────────────────────────────────────────────────────────
    scatter_b64 = ""
    if total_seqlets > 0:
        names_all = [r["name"] for r in summary_rows]
        hits_all = [r["hit_count"] for r in summary_rows]
        seqlets_all = [r["seqlet_count"] for r in summary_rows]
        scatter_b64 = _hit_vs_seqlet_scatter_b64(names_all, hits_all, seqlets_all)

    # ── co-occurrence matrix ──────────────────────────────────────────────────
    cooccurrence_b64 = ""
    motif_names = [m.name for m in motifs]
    n = len(motifs)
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

    # ── per-motif detail ──────────────────────────────────────────────────────
    motif_map = {m.name: m for m in motifs}
    motif_details = []
    for row in summary_rows:
        m = motif_map[row["name"]]
        alphas = np.array(alphas_by_motif.get(m.name, []))
        hps_counts = list(hits_per_seq_by_motif.get(m.name, {}).values())
        motif_details.append(
            dict(
                name=row["name"],
                logo_b64=row["logo_b64"],
                hit_count=row["hit_count"],
                seqlet_count=row["seqlet_count"],
                hs_ratio_str=row["hs_ratio_str"],
                hits_per_seq=row["hits_per_seq"],
                mean_alpha=row["mean_alpha"],
                alpha_hist_b64=_alpha_hist_b64(alphas),
                hits_per_seq_hist_b64=_hits_per_seq_hist_b64(hps_counts),
            )
        )

    # ── render HTML ───────────────────────────────────────────────────────────
    html = Template(_TEMPLATE).render(
        date=_date.today().isoformat(),
        n_motifs=n,
        n_seqs_total=n_seqs_total,
        total_annotations=total_annotations,
        n_seqs_annotated=len(seqs_annotated),
        annotations_per_seq=annotations_per_seq,
        total_seqlets=total_seqlets,
        overall_hits_per_seqlet=overall_hits_per_seqlet,
        scatter_b64=scatter_b64,
        run_dir=str(run_dir) if run_dir is not None else "",
        run_files=run_files or [],
        summary_rows=summary_rows,
        cooccurrence_b64=cooccurrence_b64,
        motif_details=motif_details,
    )

    with open(output_path, "w") as fh:
        fh.write(html)


def write_report_from_run_dir(
    run_dir: str | Path,
    output_path: str | Path,
    motifs_path: str | Path | None = None,
    pattern_groups: tuple[str, ...] = ("pos_patterns", "neg_patterns"),
) -> None:
    """Generate a report from a HMMMPH output directory."""
    run_path = Path(run_dir)
    annotations_path = run_path / "annotations.tsv"
    if not annotations_path.exists():
        raise FileNotFoundError(f"run directory is missing annotations.tsv: {run_path}")

    params_path = run_path / "parameters.json"
    params = {}
    if params_path.exists():
        with params_path.open() as fh:
            params = json.load(fh)

    resolved_motifs = motifs_path
    if resolved_motifs is None:
        resolved_motifs = params.get("inputs", {}).get("motifs")
    if resolved_motifs is None:
        raise ValueError("run directory has no motif path in parameters.json; pass --motifs")

    run_files = []
    for name in ("annotations.tsv", "hits.tsv", "motif_data.tsv", "summary.tsv", "parameters.json"):
        run_files.append(
            {
                "name": name,
                "status": "present" if (run_path / name).exists() else "missing",
            }
        )

    write_report(
        annotations_path=annotations_path,
        motifs_path=resolved_motifs,
        output_path=output_path,
        pattern_groups=pattern_groups,
        run_dir=run_path,
        run_files=run_files,
    )

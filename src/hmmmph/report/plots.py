"""Global diagnostic PNG figures and correlation helpers for HTML reports."""

from __future__ import annotations

import base64
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


def _fig_to_b64(fig, dpi: int = 100) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return float("nan")
    if float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy Spearman rank correlation (returns nan if < 2 points or constant)."""
    if x.size < 2 or y.size < 2:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return _pearson_corr(rx, ry)


def _abbrev(name: str) -> str:
    """pos_pattern_0 -> +/0, neg_pattern_1 -> -/1."""
    try:
        parts = name.rsplit("_", 1)
        num = parts[-1]
        sign = "+" if "pos" in parts[0] else "-"
        return f"{sign}/{num}"
    except (ValueError, IndexError):
        return name


def _hit_density_hist_b64(total_hits_per_seq: list[int]) -> str:
    """Genome-wide hit density histogram (total hits per evaluated sequence)."""
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    if total_hits_per_seq:
        arr = np.asarray(total_hits_per_seq, dtype=np.int64)
        cap = int(np.percentile(arr, 99.5)) if arr.size > 20 else int(np.max(arr))
        cap = max(cap, 1)
        clipped = np.clip(arr, 0, cap)
        bins: list[float] | int = (
            (np.arange(0, cap + 2) - 0.5).tolist() if cap <= 40 else min(40, cap + 1)
        )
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

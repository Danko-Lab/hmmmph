#!/usr/bin/env python3
"""Legacy decoder/calibration diagnostic.

This script is kept for historical regression checks. The recurrence-corrected
decoder it compares against has since become the production implementation, so
new calibration sweeps should generally use `sweep_calibration_profile.py`.

Original purpose: compare the current decoder against a recurrence-corrected decoder.

This script is meant to be run on the remote server where the large
attribution-map `.npz` files live. It reuses the same parameter-estimation
pipeline as `hmmmph annotate`, then decodes each sequence twice:

1. With the current `hmmmph.viterbi.viterbi()` implementation.
2. With a local decoder whose indexing matches the recurrence in the notes:
   a motif ending at position `i` competes with background *at prefix i+1*,
   not with background emission at the same terminal position.

If the current implementation is still overcalling because of that indexing
shift, the two summaries should diverge sharply on the real data.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hmmmph.calibration import make_sigma2_calibration_inputs
from hmmmph.emission import score_matrix
from hmmmph.io import (
    load_attribution_maps,
    load_motifs,
    load_seqlet_counts,
    load_seqlet_windows,
)
from hmmmph.params import apply_sigma2_floor, fit_sigma2, fit_sigma2_bg, make_trans_motif
from hmmmph.types import Annotation, Motif
from hmmmph.viterbi import viterbi


def _sample_bg_windows(
    attr_maps,
    max_windows: int = 20_000,
    seed: int = 0,
) -> list[np.ndarray]:
    """Match the current CLI's global-random background sampling."""
    rng = np.random.default_rng(seed)
    all_positions = []
    for am in attr_maps:
        for col in range(am.length):
            all_positions.append((am, col))
    if len(all_positions) > max_windows:
        chosen = rng.choice(len(all_positions), size=max_windows, replace=False)
        all_positions = [all_positions[i] for i in chosen]
    return [am.attributions[:, col] for am, col in all_positions]


def _viterbi_fixed(
    scores: np.ndarray,
    alphas: np.ndarray,
    motifs: list[Motif],
    trans_motif: float | np.ndarray,
) -> list[Annotation]:
    """Decoder with prefix-aligned semi-Markov recurrence.

    This uses a single DP over consumed prefix length:

        V[j] = best score for the first j positions

    Transition options for extending to prefix j+1:
    - consume position j as background
    - consume a motif that ends exactly at prefix j+1
    """
    K = len(motifs)
    if K == 0:
        return []

    lengths = np.array([m.length for m in motifs], dtype=np.int64)
    trans_arr = np.broadcast_to(np.asarray(trans_motif, dtype=np.float64), (K,))
    if trans_arr.sum() >= 1.0:
        raise ValueError(f"sum(trans_motif) must be < 1; got {trans_arr.sum():.6g}")

    log_trans = np.log(trans_arr)
    log_stay = float(np.log(1.0 - trans_arr.sum()))
    N = scores.shape[1]
    neg_inf = -np.inf

    best = np.full(N + 1, neg_inf)
    best[0] = 0.0
    back_kind = np.full(N + 1, -2, dtype=np.int64)  # -1 bg, >=0 motif index

    for end in range(1, N + 1):
        i = end - 1

        best_val = best[end - 1] + log_stay + scores[K, i]
        best_prev = -1

        for m, L in enumerate(lengths):
            start = end - L
            if start < 0:
                continue
            cand = best[start] + log_trans[m] + scores[m, start]
            if cand > best_val:
                best_val = cand
                best_prev = m

        best[end] = best_val
        back_kind[end] = best_prev

    anns: list[Annotation] = []
    idx = N
    while idx > 0:
        prev = int(back_kind[idx])
        if prev == -1:
            idx -= 1
            continue

        m = prev
        start = idx - int(lengths[m])
        anns.append(
            Annotation(
                motif_name=motifs[m].name,
                start=start,
                end=idx,
                alpha=float(alphas[m, start]),
                log_score=float(scores[m, start]),
            )
        )
        idx = start

    anns.reverse()
    return anns


def _decode_one(task: tuple) -> tuple[list[Annotation], list[Annotation]]:
    """Decode one sequence with both decoders."""
    am, motifs, trans_motif, sigma2, sigma2_bg, filter_neg = task
    scores, alphas = score_matrix(am, motifs, sigma2=sigma2, sigma2_bg=sigma2_bg)

    cur = viterbi(scores, alphas, motifs, trans_motif)
    fix = _viterbi_fixed(scores, alphas, motifs, trans_motif)

    if filter_neg:
        cur = [ann for ann in cur if ann.alpha > 0]
        fix = [ann for ann in fix if ann.alpha > 0]

    return cur, fix


def _filter_min_alpha(annotations: list[Annotation], min_alpha: float) -> list[Annotation]:
    """Retain only calls with alpha >= min_alpha."""
    if min_alpha <= 0.0:
        return annotations
    return [ann for ann in annotations if ann.alpha >= min_alpha]


@dataclass
class Summary:
    total: int
    pos: int
    neg: int
    mean_neg_alpha: float
    mean_pos_alpha: float
    per_motif: Counter
    alpha_sum: dict[str, float]


def _summarize(annotations: list[Annotation]) -> Summary:
    per_motif: Counter = Counter()
    alpha_sum: dict[str, float] = defaultdict(float)
    pos = 0
    neg = 0
    neg_alpha_sum = 0.0
    pos_alpha_sum = 0.0

    for ann in annotations:
        per_motif[ann.motif_name] += 1
        alpha_sum[ann.motif_name] += ann.alpha
        if ann.motif_name.startswith("neg_"):
            neg += 1
            neg_alpha_sum += ann.alpha
        elif ann.motif_name.startswith("pos_"):
            pos += 1
            pos_alpha_sum += ann.alpha

    return Summary(
        total=len(annotations),
        pos=pos,
        neg=neg,
        mean_neg_alpha=neg_alpha_sum / neg if neg else float("nan"),
        mean_pos_alpha=pos_alpha_sum / pos if pos else float("nan"),
        per_motif=per_motif,
        alpha_sum=dict(alpha_sum),
    )


def _format_ratio(hits: int, seqlets: int) -> str:
    if seqlets == 0:
        return "inf" if hits else "0"
    return f"{hits / seqlets:.1f}"


def _print_summary(label: str, summary: Summary, seqlet_counts: dict[str, int]) -> None:
    print(f"\n== {label} ==")
    print(
        f"total={summary.total} pos={summary.pos} neg={summary.neg} "
        f"mean_neg_alpha={summary.mean_neg_alpha:.4f} "
        f"mean_pos_alpha={summary.mean_pos_alpha:.4f}"
    )
    print("top motifs:")
    for motif_name, hits in summary.per_motif.most_common(12):
        seqlets = seqlet_counts.get(motif_name, 0)
        mean_alpha = summary.alpha_sum[motif_name] / hits if hits else float("nan")
        print(
            f"  {motif_name:20s} hits={hits:8d} seqlets={seqlets:6d} "
            f"ratio={_format_ratio(hits, seqlets):>6s} mean_alpha={mean_alpha:.4f}"
        )


def _print_biggest_deltas(
    current: Summary,
    fixed: Summary,
    seqlet_counts: dict[str, int],
    top_n: int = 20,
) -> None:
    print("\n== Largest Per-Motif Count Deltas (current - fixed) ==")
    all_motifs = set(current.per_motif) | set(fixed.per_motif)
    ranked = sorted(
        all_motifs,
        key=lambda name: abs(current.per_motif[name] - fixed.per_motif[name]),
        reverse=True,
    )
    for name in ranked[:top_n]:
        c = current.per_motif[name]
        f = fixed.per_motif[name]
        seqlets = seqlet_counts.get(name, 0)
        print(
            f"  {name:20s} current={c:8d} fixed={f:8d} "
            f"delta={c - f:8d} seqlets={seqlets:6d}"
        )


def _run_reports_for_threshold(
    min_alpha: float,
    current_anns: list[Annotation],
    fixed_anns: list[Annotation],
    seqlet_counts: dict[str, int],
) -> None:
    current_filtered = _filter_min_alpha(current_anns, min_alpha)
    fixed_filtered = _filter_min_alpha(fixed_anns, min_alpha)
    current_summary = _summarize(current_filtered)
    fixed_summary = _summarize(fixed_filtered)

    print(f"\n#### Alpha Threshold: {min_alpha:.4f} ####")
    _print_summary("Current Decoder", current_summary, seqlet_counts)
    _print_summary("Corrected Decoder", fixed_summary, seqlet_counts)
    _print_biggest_deltas(current_summary, fixed_summary, seqlet_counts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose overcalling by comparing current vs corrected decoder logic."
    )
    parser.add_argument("--motifs", required=True, help="TFModisco H5 file.")
    parser.add_argument("--attr", required=True, help="Attribution NPZ file.")
    parser.add_argument("--ohe", required=True, help="One-hot sequence NPZ file.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional text file path to write the full report to.",
    )
    parser.add_argument(
        "--pattern-groups",
        nargs="+",
        default=["pos_patterns", "neg_patterns"],
        help="Motif groups to load from the H5.",
    )
    parser.add_argument(
        "--indices",
        nargs="+",
        type=int,
        default=None,
        help="Optional subset of sequence indices to diagnose.",
    )
    parser.add_argument("--expected-gap", type=float, default=20.0)
    parser.add_argument("--sigma2-floor-frac", type=float, default=1.0)
    parser.add_argument(
        "--sigma2-cwm-trim-threshold",
        type=float,
        default=0.3,
        help=(
            "CWM support threshold used to crop seqlet windows for sigma2 fitting only. "
            "Use 0.0 to disable calibration-window cropping."
        ),
    )
    parser.add_argument("--min-snr", type=float, default=0.05)
    parser.add_argument("--max-bg-windows", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--min-alpha",
        type=float,
        default=0.0,
        help="Minimum alpha threshold applied after decoding.",
    )
    parser.add_argument(
        "--alpha-sweep",
        nargs="+",
        type=float,
        default=None,
        help="Optional list of min-alpha thresholds to summarize in one run.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes for sequence-level parallel decoding.",
    )
    parser.add_argument(
        "--keep-negative-alpha",
        action="store_true",
        help="Retain alpha <= 0 hits in both decoders.",
    )
    args = parser.parse_args()

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = args.output.open("w")

    pattern_groups = tuple(args.pattern_groups)
    indices = np.array(args.indices) if args.indices is not None else None

    print("Loading motifs and seqlets...")
    motifs = load_motifs(args.motifs, pattern_groups=pattern_groups)
    windows = load_seqlet_windows(args.motifs, motifs=motifs, pattern_groups=pattern_groups)
    seqlet_counts = load_seqlet_counts(args.motifs, pattern_groups=pattern_groups)

    print("Loading attribution maps...")
    attr_maps = load_attribution_maps(args.attr, args.ohe, indices=indices)

    print("Fitting parameters...")
    calib_motifs, calib_windows, calib_spans = make_sigma2_calibration_inputs(
        motifs,
        windows,
        threshold=args.sigma2_cwm_trim_threshold,
    )
    sigma2 = fit_sigma2(calib_motifs, calib_windows)
    calib_lengths = np.array([end - start for start, end in calib_spans.values()])
    trimmed = sum(
        1
        for motif in motifs
        if (calib_spans[motif.name][1] - calib_spans[motif.name][0]) < motif.length
    )
    bg_windows = _sample_bg_windows(
        attr_maps,
        max_windows=args.max_bg_windows,
        seed=args.seed,
    )
    sigma2_bg = fit_sigma2_bg(bg_windows)
    sigma2_bg, sigma2 = apply_sigma2_floor(
        sigma2,
        sigma2_bg,
        floor_frac=args.sigma2_floor_frac,
    )

    snr = np.array([m.cwm_sq_norm / (4.0 * m.length * s) for m, s in zip(motifs, sigma2)])
    keep_mask = snr >= args.min_snr
    motifs = [m for m, keep in zip(motifs, keep_mask) if keep]
    sigma2 = sigma2[keep_mask]
    seqlet_counts = {m.name: seqlet_counts.get(m.name, 0) for m in motifs}

    trans_motif = make_trans_motif(motifs, expected_gap=args.expected_gap)

    print(
        "Parameter summary:",
        f"K={len(motifs)}",
        f"sigma2_bg={sigma2_bg:.6g}",
        f"sigma2_min={sigma2.min():.6g}",
        f"sigma2_median={np.median(sigma2):.6g}",
        f"sigma2_max={sigma2.max():.6g}",
        f"sum_pi={trans_motif.sum():.6g}",
        f"sigma2_calib_trimmed={trimmed}/{len(motifs)}",
        f"sigma2_calib_len_min_median_max="
        f"{calib_lengths.min()}/{np.median(calib_lengths):.1f}/{calib_lengths.max()}",
    )

    current_anns: list[Annotation] = []
    fixed_anns: list[Annotation] = []
    filter_neg = not args.keep_negative_alpha
    tasks = [(am, motifs, trans_motif, sigma2, sigma2_bg, filter_neg) for am in attr_maps]

    if args.workers > 1:
        print(f"Decoding {len(tasks)} sequences with {args.workers} workers...")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for idx, (cur, fix) in enumerate(pool.map(_decode_one, tasks), start=1):
                if idx % 1000 == 0:
                    print(f"Decoded {idx} sequences...")
                current_anns.extend(cur)
                fixed_anns.extend(fix)
    else:
        print(f"Decoding {len(tasks)} sequences serially...")
        for idx, task in enumerate(tasks, start=1):
            if idx % 1000 == 0:
                print(f"Decoded {idx} sequences...")
            cur, fix = _decode_one(task)
            current_anns.extend(cur)
            fixed_anns.extend(fix)

    thresholds = args.alpha_sweep if args.alpha_sweep is not None else [args.min_alpha]
    for threshold in thresholds:
        _run_reports_for_threshold(threshold, current_anns, fixed_anns, seqlet_counts)


if __name__ == "__main__":
    main()

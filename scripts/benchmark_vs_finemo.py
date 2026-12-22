#!/usr/bin/env python3
"""Benchmark HMMMPH model configurations head-to-head against TFModisco seqlets and Fi-NeMo.

Example:
    uv run python scripts/benchmark_vs_finemo.py \
        --motifs modisco.h5 --attr attr.npz --ohe ohe.npz \
        --output-dir bench_out \
        --finemo-hits finemo/hits.tsv \
        --models student_t:hybrid:single student_t:projected:single \
                 student_t:hypothetical:single student_t:hybrid:two_state \
                 gaussian_bayes:hybrid:two_state gaussian:hypothetical:single \
        --run-null-fpr --max-sequences 2000
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.lib import format as np_format

from hmmmph.calibration import make_sigma2_calibration_inputs
from hmmmph.emission import VALID_ATTR_MODES, VALID_EMISSION_MODELS, information_content
from hmmmph.eval import EvalReport, evaluate_annotations, make_null_attr_maps
from hmmmph.io import (
    load_annotations,
    load_attribution_maps,
    load_finemo_hits,
    load_motifs,
    load_region_intervals,
    load_region_starts,
    load_seqlet_intervals,
    load_seqlet_windows,
    trim_motifs_by_contrib_scores,
    write_annotations,
)
from hmmmph.params import (
    apply_sigma2_floor,
    estimate_bg_freqs,
    fit_active_bg_scale,
    fit_alpha_priors,
    fit_sigma2,
    fit_sigma2_bg,
    fit_student_t_scale,
    make_trans_motif,
    sample_bg_windows,
    sample_projected_bg_windows,
)
from hmmmph.types import Annotation, AttributionMap, Motif, expand_revcomp_motifs
from hmmmph.viterbi import VALID_BACKGROUND_MODELS, ViterbiDecoder


def _fmt(val: float) -> str:
    if np.isnan(val):
        return "nan"
    if np.isinf(val):
        return "inf"
    return f"{val:.5g}"


def _parse_model_spec(spec: str) -> tuple[str, str, str]:
    """Parse ``emission_model:attr_mode:background_model`` into a 3-tuple."""
    parts = spec.split(":")
    if len(parts) == 1:
        em, am, bg = parts[0], "hybrid", "single"
    elif len(parts) == 2:
        em, am, bg = parts[0], parts[1], "single"
    elif len(parts) == 3:
        em, am, bg = parts
    else:
        raise ValueError(
            f"Invalid --models entry {spec!r}; expected emission[:attr[:background]]"
        )
    if em not in VALID_EMISSION_MODELS:
        raise ValueError(f"Unknown emission_model {em!r} in {spec!r}")
    if am not in VALID_ATTR_MODES:
        raise ValueError(f"Unknown attr_mode {am!r} in {spec!r}")
    if bg not in VALID_BACKGROUND_MODELS:
        raise ValueError(f"Unknown background_model {bg!r} in {spec!r}")
    return em, am, bg


_WORKER_DECODER: ViterbiDecoder | None = None
_WORKER_KWARGS: dict[str, object] | None = None
_WORKER_MAPS: list[AttributionMap] | None = None


def _decode_chunk_worker(indices_slice: tuple[int, int]) -> list[list[Annotation]]:
    assert _WORKER_DECODER is not None and _WORKER_KWARGS is not None and _WORKER_MAPS is not None
    lo, hi = indices_slice
    return [_WORKER_DECODER.annotate(_WORKER_MAPS[i], **_WORKER_KWARGS) for i in range(lo, hi)]


def _decode_maps(
    decoder: ViterbiDecoder,
    decode_kwargs: dict[str, object],
    attr_maps: list[AttributionMap],
    workers: int = 1,
) -> list[list[Annotation]]:
    if not attr_maps:
        return []
    if workers <= 1 or len(attr_maps) < 4:
        return [decoder.annotate(am, **decode_kwargs) for am in attr_maps]

    # Warm up Numba JIT in parent before forking so child processes reuse compiled code.
    first_res = decoder.annotate(attr_maps[0], **decode_kwargs)
    rem = len(attr_maps) - 1
    n_workers = min(workers, rem)
    chunk_size = max(1, (rem + n_workers * 4 - 1) // (n_workers * 4))
    slices = [
        (1 + i, min(len(attr_maps), 1 + i + chunk_size))
        for i in range(0, rem, chunk_size)
    ]

    global _WORKER_DECODER, _WORKER_KWARGS, _WORKER_MAPS
    _WORKER_DECODER = decoder
    _WORKER_KWARGS = decode_kwargs
    _WORKER_MAPS = attr_maps
    try:
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            chunks = list(ex.map(_decode_chunk_worker, slices))
    finally:
        _WORKER_DECODER = None
        _WORKER_KWARGS = None
        _WORKER_MAPS = None

    out: list[list[Annotation]] = [first_res]
    for ch in chunks:
        out.extend(ch)
    return out


def _run_hmmmph_model(
    *,
    emission_model: str,
    attr_mode: str,
    background_model: str,
    decode_motifs_fwd: list[Motif],
    calib_motifs_kept: list[Motif],
    calib_windows: list[tuple[Motif, np.ndarray]],
    sigma2_raw_kept: np.ndarray,
    sigma2_floored_kept: np.ndarray,
    sigma2_bg_raw: float,
    sigma2_bg_floored: float,
    bg_windows: list[np.ndarray],
    bg_proj_windows: list[np.ndarray],
    bg_freqs: np.ndarray,
    attr_maps: list[AttributionMap],
    sequence_ids: list[str],
    revcomp: bool,
    expected_gap: float,
    prior_mode: str,
    seq_weight: float,
    pwm_pseudocount: float,
    student_t_df: float,
    hybrid_proj_weight: float,
    expected_quiet_len: float,
    expected_active_len: float,
    active_bg_quantile: float = 80.0,
    workers: int = 1,
) -> tuple[dict[str, list[Annotation]], ViterbiDecoder, dict[str, object], float]:
    """Calibrate and decode one HMMMPH model configuration."""
    alpha_mu = None
    alpha_sigma = None
    s2_bg_proj = None
    s2_bg_quiet = None
    s2_bg_quiet_proj = None

    if emission_model == "gaussian":
        run_sigma2_fwd = sigma2_floored_kept
        run_sigma2_bg = sigma2_bg_floored
        if background_model == "two_state":
            s2_bg_quiet = max(min(sigma2_bg_raw, run_sigma2_bg), 1e-12)
    else:
        p_mode = "log_normal" if emission_model == "student_t" else "normal"
        alpha_mu, alpha_sigma = fit_alpha_priors(calib_motifs_kept, calib_windows, mode=p_mode)
        s2_dof3 = sigma2_raw_kept * (4.0 / 3.0)
        if emission_model == "student_t":
            run_sigma2_bg = fit_student_t_scale(bg_windows, s2_dof3, dof=3.0, floor_frac=0.05)
            s2_bg_proj = fit_student_t_scale(
                bg_proj_windows, sigma2_raw_kept, dof=1.0, floor_frac=0.05
            )
            if background_model == "two_state":
                qh = fit_student_t_scale(bg_windows, dof=3.0)
                qp = fit_student_t_scale(bg_proj_windows, dof=1.0)
                run_sigma2_bg = fit_active_bg_scale(
                    bg_windows,
                    s2_dof3,
                    dof=3.0,
                    quantile=active_bg_quantile,
                    floor_frac=0.05,
                )
                s2_bg_proj = fit_active_bg_scale(
                    bg_proj_windows,
                    sigma2_raw_kept,
                    dof=1.0,
                    quantile=active_bg_quantile,
                    floor_frac=0.05,
                )
                s2_bg_quiet = max(min(qh, run_sigma2_bg), 1e-12)
                s2_bg_quiet_proj = max(min(qp, s2_bg_proj), 1e-12)
        else:
            run_sigma2_bg = fit_active_bg_scale(
                bg_windows,
                s2_dof3,
                dof=3.0,
                quantile=active_bg_quantile,
                floor_frac=0.05,
            )
            s2_bg_proj = fit_active_bg_scale(
                bg_proj_windows,
                sigma2_raw_kept,
                dof=1.0,
                quantile=active_bg_quantile,
                floor_frac=0.05,
            )
            if background_model == "two_state":
                qh = fit_student_t_scale(bg_windows, dof=3.0)
                qp = fit_student_t_scale(bg_proj_windows, dof=1.0)
                s2_bg_quiet = max(min(qh, run_sigma2_bg), 1e-12)
                s2_bg_quiet_proj = max(min(qp, s2_bg_proj), 1e-12)
        run_sigma2_fwd = np.full(len(decode_motifs_fwd), run_sigma2_bg, dtype=np.float64)

    if revcomp:
        motifs_dec = expand_revcomp_motifs(decode_motifs_fwd)
        sigma2_dec = np.repeat(run_sigma2_fwd, 2)
        if alpha_mu is not None and alpha_sigma is not None:
            alpha_mu = np.repeat(alpha_mu, 2)
            alpha_sigma = np.repeat(alpha_sigma, 2)
    else:
        motifs_dec = decode_motifs_fwd
        sigma2_dec = run_sigma2_fwd

    trans_motif = make_trans_motif(motifs_dec, expected_gap=expected_gap, prior_mode=prior_mode)
    decoder = ViterbiDecoder(
        motifs_dec,
        trans_motif,
        bg_freqs=bg_freqs,
        pwm_pseudocount=pwm_pseudocount,
        background_model=background_model,
        expected_quiet_len=expected_quiet_len,
        expected_active_len=expected_active_len,
    )
    decode_kwargs: dict[str, object] = dict(
        sigma2=sigma2_dec,
        sigma2_bg=run_sigma2_bg,
        bg_freqs=bg_freqs,
        filter_negative_alpha=True,
        min_alpha=0.0,
        seq_weight=seq_weight,
        pwm_pseudocount=pwm_pseudocount,
        emission_model=emission_model,
        attr_mode=attr_mode,
        alpha_mu=alpha_mu,
        alpha_sigma=alpha_sigma,
        student_t_df=student_t_df,
        hybrid_proj_weight=hybrid_proj_weight,
        sigma2_bg_proj=s2_bg_proj,
        sigma2_bg_quiet=s2_bg_quiet,
        sigma2_bg_quiet_proj=s2_bg_quiet_proj,
    )

    t0 = time.perf_counter()
    decoded = _decode_maps(decoder, decode_kwargs, attr_maps, workers=workers)
    hits_by_seq = {sid: anns for sid, anns in zip(sequence_ids, decoded)}
    elapsed = time.perf_counter() - t0
    return hits_by_seq, decoder, decode_kwargs, elapsed


def _summary_row(
    label: str,
    report: EvalReport,
    *,
    decode_seconds: float = float("nan"),
    zero_null_hits_per_kb: float = float("nan"),
    shuffled_null_hits_per_kb: float = float("nan"),
) -> dict[str, object]:
    short = report.by_length_bucket["short"]
    med = report.by_length_bucket["medium"]
    lng = report.by_length_bucket["long"]
    return {
        "method": label,
        "total_hits": report.total_hits,
        "hits_per_seq": _fmt(report.hits_per_seq),
        "hits_per_kb": _fmt(report.hits_per_kb),
        "seqlets_total": report.seqlet_recall.total_seqlets,
        "seqlet_recall": _fmt(report.seqlet_recall.recall),
        "strand_recall": _fmt(report.seqlet_recall.strand_recall),
        "any_motif_recall": _fmt(report.seqlet_recall.any_motif_recall),
        "median_center_offset_bp": _fmt(report.seqlet_recall.median_center_offset),
        "r2_proj": _fmt(report.reconstruction.global_r2_proj),
        "median_seq_r2_proj": _fmt(report.reconstruction.median_seq_r2_proj),
        "corr_proj": _fmt(report.reconstruction.global_corr_proj),
        "r2_hyp": _fmt(report.reconstruction.global_r2_hyp),
        "corr_hyp": _fmt(report.reconstruction.global_corr_hyp),
        "cwm_cos_proj_weighted": _fmt(report.cwm_similarity.weighted_cos_proj),
        "cwm_cos_proj_macro": _fmt(report.cwm_similarity.macro_cos_proj),
        "cwm_cos_hyp_weighted": _fmt(report.cwm_similarity.weighted_cos_hyp),
        "short_hits": short.n_hits,
        "short_recall": _fmt(short.seqlet_recall),
        "short_cwm_cos_proj": _fmt(short.weighted_cwm_cos_proj),
        "medium_recall": _fmt(med.seqlet_recall),
        "long_recall": _fmt(lng.seqlet_recall),
        "frac_hits_overlapping": _fmt(report.fragmentation.frac_hits_overlapping),
        "overlapping_pairs_same_motif": report.fragmentation.overlapping_pairs_same_motif,
        "tight_same_motif_pairs": report.fragmentation.tight_same_motif_pairs,
        "null_zero_hits_per_kb": _fmt(zero_null_hits_per_kb),
        "null_shuffled_hits_per_kb": _fmt(shuffled_null_hits_per_kb),
        "decode_seconds": _fmt(decode_seconds),
    }


def _peek_npz_seq_len(path: Path) -> int:
    """Return the sequence length (axis 2) of the leading array in an npz without reading data."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            npy_names = [n for n in zf.namelist() if n.endswith(".npy")]
            member = "arr_0.npy" if "arr_0.npy" in npy_names else npy_names[0]
            with zf.open(member) as fh:
                version = np_format.read_magic(fh)
                shape, _, _ = np_format._read_array_header(fh, version)
                return int(shape[2])
    with np.load(path) as data:
        key = "arr_0" if "arr_0" in data else list(data.keys())[0]
        return int(data[key].shape[2])


def _write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark HMMMPH models against TFModisco seqlets and Fi-NeMo hits.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--motifs", required=True, type=Path, help="TFModisco H5 file.")
    parser.add_argument("--attr", required=True, type=Path, help="Attribution NPZ file.")
    parser.add_argument("--ohe", required=True, type=Path, help="One-hot sequence NPZ file.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory.")
    parser.add_argument(
        "--pattern-groups",
        nargs="+",
        default=["pos_patterns", "neg_patterns"],
    )
    parser.add_argument("--indices", nargs="+", type=int, default=None)
    parser.add_argument("--max-sequences", type=int, default=None)
    parser.add_argument(
        "--crop-width",
        type=int,
        default=None,
        help=(
            "Optional central crop width (e.g. 1000 to match TFModisco seqlets "
            "inside 2114 bp regions)."
        ),
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=[
            "student_t:hybrid:single",
            "student_t:projected:single",
            "gaussian:hypothetical:single",
        ],
        help="HMMMPH model specs formatted as emission[:attr[:background]].",
    )
    parser.add_argument(
        "--hmmmph-tsv",
        nargs="*",
        default=[],
        metavar="LABEL=PATH",
        help="Optional pre-computed HMMMPH annotation TSVs to evaluate.",
    )
    parser.add_argument(
        "--finemo-hits",
        nargs="*",
        default=[],
        metavar="[LABEL=]PATH",
        help="Optional Fi-NeMo hits.tsv(.gz) files to evaluate on the exact same metrics.",
    )
    parser.add_argument(
        "--regions-npz",
        type=Path,
        default=None,
        help=(
            "Optional Fi-NeMo regions.npz providing per-region genomic 'start' "
            "coordinates for converting genomic Fi-NeMo hits to window-relative coordinates."
        ),
    )
    parser.add_argument("--finemo-seq-id-col", default=None)
    parser.add_argument(
        "--save-hits",
        action="store_true",
        help="Write per-model HMMMPH annotation TSVs inside --output-dir.",
    )
    parser.add_argument(
        "--refit-alpha-for-r2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Refit per-hit non-negative amplitudes when computing R^2 for "
            "apples-to-apples comparisons."
        ),
    )
    parser.add_argument(
        "--run-null-fpr",
        action="store_true",
        help="Run zero & shuffled null FPR checks.",
    )
    parser.add_argument("--null-max-sequences", type=int, default=200)
    parser.add_argument("--decode-cwm-trim-threshold", type=float, default=0.3)
    parser.add_argument("--expected-gap", type=float, default=20.0)
    parser.add_argument("--prior-mode", choices=("uniform", "seqlet"), default="seqlet")
    parser.add_argument("--seq-weight", type=float, default=0.25)
    parser.add_argument("--pwm-pseudocount", type=float, default=1.0)
    parser.add_argument("--student-t-df", type=float, default=4.0)
    parser.add_argument("--hybrid-proj-weight", type=float, default=0.5)
    parser.add_argument("--expected-quiet-len", type=float, default=200.0)
    parser.add_argument("--expected-active-len", type=float, default=150.0)
    parser.add_argument("--active-bg-quantile", type=float, default=80.0)
    parser.add_argument("--revcomp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--uniform-bg-freqs", action="store_true")
    parser.add_argument("--min-snr", type=float, default=0.05)
    parser.add_argument("--min-mean-ic", type=float, default=0.0)
    parser.add_argument("--min-informative-cols", type=int, default=0)
    parser.add_argument("--informative-ic-threshold", type=float, default=0.5)
    parser.add_argument("--min-overlap-frac", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    pattern_groups = tuple(args.pattern_groups)
    indices = np.array(args.indices) if args.indices is not None else None

    full_seq_len = _peek_npz_seq_len(args.attr)
    crop_offset = (
        (full_seq_len - args.crop_width) // 2 if args.crop_width is not None else 0
    )

    motifs_all = load_motifs(args.motifs, pattern_groups=pattern_groups)
    windows_all = load_seqlet_windows(args.motifs, motifs=motifs_all, pattern_groups=pattern_groups)
    attr_maps = load_attribution_maps(
        args.attr,
        args.ohe,
        indices=indices,
        max_examples=args.max_sequences,
        crop_width=args.crop_width,
        warn_projected=False,
    )
    window_width = attr_maps[0].length if attr_maps else None
    sequence_ids = [
        str(int(indices[i])) if indices is not None else str(i) for i in range(len(attr_maps))
    ]
    seq_id_set = set(sequence_ids)

    decode_motifs_all, decode_spans_all, _ = trim_motifs_by_contrib_scores(
        args.motifs,
        motifs_all,
        threshold=args.decode_cwm_trim_threshold,
        pattern_groups=pattern_groups,
    )
    calib_motifs_all, calib_windows_all, _ = make_sigma2_calibration_inputs(
        motifs_all, windows_all, spans=decode_spans_all
    )
    sigma2_raw_all = fit_sigma2(calib_motifs_all, calib_windows_all)
    bg_windows = sample_bg_windows(attr_maps, seed=args.seed)
    bg_proj_windows = sample_projected_bg_windows(attr_maps, seed=args.seed)
    sigma2_bg_raw = fit_sigma2_bg(bg_windows)
    sigma2_bg_floored, sigma2_floored_all = apply_sigma2_floor(
        sigma2_raw_all, sigma2_bg_raw, floor_frac=1.0
    )

    snr_all = np.array(
        [
            m.cwm_sq_norm / (4.0 * m.length * s)
            for m, s in zip(decode_motifs_all, sigma2_floored_all)
        ]
    )
    ic_tracks = [information_content(m.pwm) for m in decode_motifs_all]
    mean_ic_all = np.array([ic.mean() for ic in ic_tracks])
    inf_cols_all = np.array([(ic >= args.informative_ic_threshold).sum() for ic in ic_tracks])
    keep_mask = (
        (snr_all >= args.min_snr)
        & (mean_ic_all >= args.min_mean_ic)
        & (inf_cols_all >= args.min_informative_cols)
    )
    decode_motifs_fwd = [m for m, k in zip(decode_motifs_all, keep_mask) if k]
    calib_motifs_kept = [m for m, k in zip(calib_motifs_all, keep_mask) if k]
    sigma2_raw_kept = sigma2_raw_all[keep_mask]
    sigma2_floored_kept = sigma2_floored_all[keep_mask]

    print(
        f"Loaded {len(attr_maps)} sequences (len={window_width}, crop_offset={crop_offset}); "
        f"kept {len(decode_motifs_fwd)}/{len(decode_motifs_all)} motifs "
        f"(sigma2_bg_raw={sigma2_bg_raw:.3e}, sigma2_bg_floored={sigma2_bg_floored:.3e})."
    )

    bg_freqs = (
        np.full(4, 0.25, dtype=np.float64)
        if args.uniform_bg_freqs
        else estimate_bg_freqs(attr_maps)
    )
    seqlets = load_seqlet_intervals(
        args.motifs,
        pattern_groups=pattern_groups,
        trim_spans=decode_spans_all,
        allowed_seq_ids=seq_id_set,
    )
    print(f"Loaded {len(seqlets)} TFModisco seqlets across {len(attr_maps)} sequences.")

    null_zero_maps = (
        make_null_attr_maps(attr_maps[: args.null_max_sequences], mode="zero", seed=args.seed)
        if args.run_null_fpr
        else []
    )
    null_shuf_maps = (
        make_null_attr_maps(attr_maps[: args.null_max_sequences], mode="shuffled", seed=args.seed)
        if args.run_null_fpr
        else []
    )
    null_bp = sum(am.length for am in null_zero_maps)

    summary_rows: list[dict[str, object]] = []
    per_motif_rows: list[dict[str, object]] = []

    def _record(label: str, report: EvalReport, **extras: float) -> None:
        summary_rows.append(_summary_row(label, report, **extras))
        for pm in report.per_motif:
            per_motif_rows.append(
                {
                    "method": label,
                    "motif_name": pm.motif_name,
                    "length": pm.length,
                    "length_bucket": pm.length_bucket,
                    "n_hits": pm.n_hits,
                    "n_seqlets": pm.n_seqlets,
                    "hits_per_seqlet": _fmt(pm.hits_per_seqlet),
                    "seqlet_recall": _fmt(pm.seqlet_recall),
                    "strand_recall": _fmt(pm.strand_recall),
                    "any_motif_recall": _fmt(pm.any_motif_recall),
                    "median_center_offset_bp": _fmt(pm.median_center_offset),
                    "cwm_cos_proj": _fmt(pm.cwm_cos_proj),
                    "cwm_cos_hyp": _fmt(pm.cwm_cos_hyp),
                    "mean_alpha": _fmt(pm.mean_alpha),
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for spec in args.models:
        em, am_mode, bg_mode = _parse_model_spec(spec)
        label = f"{em}:{am_mode}:{bg_mode}"
        hits_by_seq, decoder, dec_kwargs, elapsed = _run_hmmmph_model(
            emission_model=em,
            attr_mode=am_mode,
            background_model=bg_mode,
            decode_motifs_fwd=decode_motifs_fwd,
            calib_motifs_kept=calib_motifs_kept,
            calib_windows=calib_windows_all,
            sigma2_raw_kept=sigma2_raw_kept,
            sigma2_floored_kept=sigma2_floored_kept,
            sigma2_bg_raw=sigma2_bg_raw,
            sigma2_bg_floored=sigma2_bg_floored,
            bg_windows=bg_windows,
            bg_proj_windows=bg_proj_windows,
            bg_freqs=bg_freqs,
            attr_maps=attr_maps,
            sequence_ids=sequence_ids,
            revcomp=args.revcomp,
            expected_gap=args.expected_gap,
            prior_mode=args.prior_mode,
            seq_weight=args.seq_weight,
            pwm_pseudocount=args.pwm_pseudocount,
            student_t_df=args.student_t_df,
            hybrid_proj_weight=args.hybrid_proj_weight,
            expected_quiet_len=args.expected_quiet_len,
            expected_active_len=args.expected_active_len,
            active_bg_quantile=args.active_bg_quantile,
            workers=args.workers,
        )
        if args.save_hits:
            safe_label = label.replace(":", "__")
            write_annotations(
                args.output_dir / f"hits_{safe_label}.tsv",
                ((sid, hits_by_seq.get(sid, [])) for sid in sequence_ids),
            )
        zero_fpr = float("nan")
        shuf_fpr = float("nan")
        if args.run_null_fpr and null_bp > 0:
            z_hits = sum(
                len(a) for a in _decode_maps(decoder, dec_kwargs, null_zero_maps, args.workers)
            )
            s_hits = sum(
                len(a) for a in _decode_maps(decoder, dec_kwargs, null_shuf_maps, args.workers)
            )
            zero_fpr = 1000.0 * z_hits / null_bp
            shuf_fpr = 1000.0 * s_hits / null_bp

        rep = evaluate_annotations(
            hits_by_seq,
            attr_maps,
            decode_motifs_all,
            seqlets,
            sequence_ids=sequence_ids,
            min_overlap_frac=args.min_overlap_frac,
            refit_alpha=args.refit_alpha_for_r2,
        )
        _record(
            label,
            rep,
            decode_seconds=elapsed,
            zero_null_hits_per_kb=zero_fpr,
            shuffled_null_hits_per_kb=shuf_fpr,
        )

    for entry in args.hmmmph_tsv:
        label, path_str = entry.split("=", 1) if "=" in entry else (Path(entry).stem, entry)
        hits = load_annotations(path_str)
        rep = evaluate_annotations(
            hits,
            attr_maps,
            decode_motifs_all,
            seqlets,
            sequence_ids=sequence_ids,
            min_overlap_frac=args.min_overlap_frac,
            refit_alpha=args.refit_alpha_for_r2,
        )
        _record(label, rep)

    region_intervals = None
    region_starts = None
    if args.regions_npz is not None:
        try:
            region_intervals = load_region_intervals(args.regions_npz)
        except ValueError:
            region_starts = load_region_starts(args.regions_npz)
    for entry in args.finemo_hits:
        if "=" in entry:
            label, path_str = entry.split("=", 1)
        else:
            label = "finemo" if len(args.finemo_hits) == 1 else Path(entry).stem
            path_str = entry
        fn_hits = load_finemo_hits(
            path_str,
            seq_id_col=args.finemo_seq_id_col,
            region_starts=region_starts,
            region_intervals=region_intervals,
            crop_offset=crop_offset,
            window_width=window_width,
            allowed_seq_ids=seq_id_set,
        )
        rep = evaluate_annotations(
            fn_hits,
            attr_maps,
            decode_motifs_all,
            seqlets,
            sequence_ids=sequence_ids,
            min_overlap_frac=args.min_overlap_frac,
            refit_alpha=True,
        )
        _record(label, rep)

    _write_tsv(args.output_dir / "benchmark_summary.tsv", summary_rows)
    _write_tsv(args.output_dir / "per_motif_eval.tsv", per_motif_rows)

    print(
        f"{'method':<32} {'hits':>8} {'rec':>7} {'s_rec':>7} "
        f"{'R2_p':>7} {'CWM_p':>7} {'sRec':>7} {'ov%':>6} {'zFPR/kb':>8}"
    )
    print("-" * 100)
    for r in summary_rows:
        print(
            f"{str(r['method']):<32} {int(r['total_hits']):>8} "
            f"{str(r['seqlet_recall']):>7} {str(r['strand_recall']):>7} "
            f"{str(r['r2_proj']):>7} {str(r['cwm_cos_proj_weighted']):>7} "
            f"{str(r['short_recall']):>7} {str(r['frac_hits_overlapping']):>6} "
            f"{str(r['null_zero_hits_per_kb']):>8}"
        )


if __name__ == "__main__":
    main()

"""HTML report assembly, companion TSV export, and QC/metaplot orchestration."""

from __future__ import annotations

import csv
import importlib.resources as importlib_resources
import resource
import sys
import time
from collections import defaultdict
from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np
from jinja2 import Template

from hmmmph.eval import EvalReport, evaluate_annotations
from hmmmph.io import (
    load_annotations,
    load_attribution_batch,
    load_attribution_batch_from_bigwig,
    load_contrib_scores,
    load_motifs,
    load_region_intervals,
    load_region_intervals_bed,
    load_seqlet_counts,
    load_seqlet_intervals,
    peek_npz_seq_len,
    resolve_bigwig_region_layout,
    trim_motifs_by_contrib_scores,
)
from hmmmph.metaplot import (
    MotifMetaplot,
    compute_metaplots_from_array,
    compute_metaplots_from_bigwigs,
    load_signal_npz,
)
from hmmmph.report.plots import (
    _cooccurrence_b64,
    _hit_density_hist_b64,
    _hit_vs_seqlet_scatter_b64,
    _qc_recall_vs_cwm_scatter_b64,
)
from hmmmph.report.svg import (
    _alpha_hist_b64,
    _hits_per_seq_hist_b64,
    _logo_b64,
    _metaplot_b64,
)
from hmmmph.types import Annotation, Motif


def _peak_rss_mb() -> float:
    """Return the current process peak RSS in MiB."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0


def _log_report(verbose: bool, msg: str, t0: float) -> None:
    if verbose:
        dt = time.perf_counter() - t0
        print(f"  [report] {msg} [{dt:.2f}s, peak RSS {_peak_rss_mb():.1f} MiB]", flush=True)


def _fmt_opt(val: float | None, fmt: str = "{:.3f}", *, missing: str = "—") -> str:
    if val is None or np.isnan(val):
        return missing
    return fmt.format(val)


def _write_companion_tsvs(
    tsv_dir: Path,
    summary_rows: list[dict[str, Any]],
    motif_names: list[str],
    hits_per_seq_by_motif: dict[str, dict[str, int]],
    all_seq_ids: list[str],
    *,
    has_posteriors: bool = False,
) -> None:
    tsv_dir.mkdir(parents=True, exist_ok=True)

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
    if has_posteriors:
        fieldnames.extend(["mean_posterior", "median_posterior", "mean_occupancy"])
    with report_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for r in summary_rows:
            row_dict: dict[str, Any] = {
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
                "seqlet_recall": _fmt_opt(r["seqlet_recall"], "{:.4f}", missing="nan"),
                "strand_recall": _fmt_opt(r["strand_recall"], "{:.4f}", missing="nan"),
                "any_motif_recall": _fmt_opt(r["any_motif_recall"], "{:.4f}", missing="nan"),
                "median_center_offset_bp": _fmt_opt(
                    r["median_center_offset"], "{:.2f}", missing="nan"
                ),
                "cwm_similarity_proj": _fmt_opt(r["cwm_cos_proj"], "{:.4f}", missing="nan"),
                "cwm_similarity_hyp": _fmt_opt(r["cwm_cos_hyp"], "{:.4f}", missing="nan"),
                "metaplot_hits_used": r.get("metaplot_hits_used", 0),
            }
            if has_posteriors:
                row_dict["mean_posterior"] = _fmt_opt(r["mean_posterior"], "{:.4f}", missing="nan")
                row_dict["median_posterior"] = _fmt_opt(
                    r["median_posterior"], "{:.4f}", missing="nan"
                )
                row_dict["mean_occupancy"] = _fmt_opt(r["mean_occupancy"], "{:.4f}", missing="nan")
            writer.writerow(row_dict)

    occ_path = tsv_dir / "motif_occurrences.tsv"
    with occ_path.open("w", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["sequence_id", *motif_names, "total"])
        for sid in all_seq_ids:
            counts = [hits_per_seq_by_motif.get(m, {}).get(sid, 0) for m in motif_names]
            writer.writerow([sid, *counts, sum(counts)])


def _collect_annotation_stats(
    hits_by_seq: dict[str, list[Annotation]],
) -> tuple[
    dict[str, list[float]],
    dict[str, list[float]],
    dict[str, list[float]],
    dict[str, int],
    dict[str, set[str]],
    dict[str, dict[str, int]],
    dict[str, int],
    dict[str, int],
    set[str],
]:
    alphas_by_motif: dict[str, list[float]] = defaultdict(list)
    posteriors_by_motif: dict[str, list[float]] = defaultdict(list)
    occupancies_by_motif: dict[str, list[float]] = defaultdict(list)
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
            if ann.posterior_prob is not None:
                posteriors_by_motif[ann.motif_name].append(ann.posterior_prob)
            if ann.motif_occupancy is not None:
                occupancies_by_motif[ann.motif_name].append(ann.motif_occupancy)
            if ann.strand == "+":
                strands_pos_by_motif[ann.motif_name] += 1
            seqs_by_motif[ann.motif_name].add(seq_id)
            hits_per_seq_by_motif[ann.motif_name][seq_id] += 1
            if ann.motif_name not in decoded_len_by_motif:
                decoded_len_by_motif[ann.motif_name] = ann.end - ann.start

    return (
        alphas_by_motif,
        posteriors_by_motif,
        occupancies_by_motif,
        strands_pos_by_motif,
        seqs_by_motif,
        hits_per_seq_by_motif,
        total_hits_per_seq_map,
        decoded_len_by_motif,
        all_seq_ids,
    )


def _build_summary_rows(
    motifs_raw: list[Motif],
    trimmed_motifs: list[Motif],
    contrib_scores: dict[str, np.ndarray],
    alphas_by_motif: dict[str, list[float]],
    posteriors_by_motif: dict[str, list[float]],
    occupancies_by_motif: dict[str, list[float]],
    strands_pos_by_motif: dict[str, int],
    seqs_by_motif: dict[str, set[str]],
    hits_per_seq_by_motif: dict[str, dict[str, int]],
    decoded_len_by_motif: dict[str, int],
    seqlet_counts: dict[str, int],
    total_seqs: int,
    eval_report: EvalReport | None,
    empirical_hit_cwms: dict[str, np.ndarray],
    metaplots: dict[str, MotifMetaplot],
    signal_label: str,
) -> list[dict[str, Any]]:
    per_motif_eval_map = (
        {pm.motif_name: pm for pm in eval_report.per_motif} if eval_report is not None else {}
    )
    trimmed_by_name = {m.name: m for m in trimmed_motifs}

    summary_rows: list[dict[str, Any]] = []
    for m in motifs_raw:
        alphas = np.array(alphas_by_motif.get(m.name, []), dtype=np.float64)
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
        posts = np.array(posteriors_by_motif.get(m.name, []), dtype=np.float64)
        occs = np.array(occupancies_by_motif.get(m.name, []), dtype=np.float64)
        mean_post = float(posts.mean()) if posts.size else None
        median_post = float(np.median(posts)) if posts.size else None
        mean_occ = float(occs.mean()) if occs.size else None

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

        mp = metaplots.get(m.name)
        mp_thumb_b64 = (
            _metaplot_b64(mp, signal_label=signal_label, thumbnail=True) if mp is not None else ""
        )
        mp_full_b64 = (
            _metaplot_b64(mp, signal_label=signal_label, thumbnail=False) if mp is not None else ""
        )

        pm = per_motif_eval_map.get(m.name)
        seq_rec = pm.seqlet_recall if pm is not None else None
        str_rec = pm.strand_recall if pm is not None else None
        any_rec = pm.any_motif_recall if pm is not None else None
        med_off = pm.median_center_offset if pm is not None else None
        cwm_p = pm.cwm_cos_proj if pm is not None else None
        cwm_h = pm.cwm_cos_hyp if pm is not None else None

        default_len = trimmed_by_name[m.name].length if m.name in trimmed_by_name else m.length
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
                alpha_hist_b64=_alpha_hist_b64(alphas),
                hits_per_seq_hist_b64=_hits_per_seq_hist_b64(
                    list(hits_per_seq_by_motif.get(m.name, {}).values())
                ),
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
                mean_posterior=mean_post,
                median_posterior=median_post,
                mean_occupancy=mean_occ,
                mean_posterior_str=_fmt_opt(mean_post, "{:.3f}"),
                mean_occupancy_str=_fmt_opt(mean_occ, "{:.3f}"),
                post_low_flag=(mean_post is not None and mean_post < 0.5),
                post_high_flag=(mean_post is not None and mean_post >= 0.8),
            )
        )

    summary_rows.sort(key=lambda r: r["hit_count"], reverse=True)
    return summary_rows


def _compute_cooccurrence_b64(
    motif_names: list[str],
    all_seq_ids: set[str],
    seqs_by_motif: dict[str, set[str]],
) -> str:
    n = len(motif_names)
    if n < 2:
        return ""
    name_to_idx = {name: i for i, name in enumerate(motif_names)}
    matrix = np.zeros((n, n), dtype=int)
    for seq_id in all_seq_ids:
        present = [
            name_to_idx[name] for name in motif_names if seq_id in seqs_by_motif.get(name, set())
        ]
        for i in present:
            matrix[i, i] += 1
        for a in range(len(present)):
            for b in range(a + 1, len(present)):
                matrix[present[a], present[b]] += 1
                matrix[present[b], present[a]] += 1
    return _cooccurrence_b64(matrix, motif_names)


def write_report(
    annotations_path: str | Path,
    motifs_path: str | Path,
    output_path: str | Path,
    pattern_groups: tuple[str, ...] = ("pos_patterns", "neg_patterns"),
    n_seqs_total: int | None = None,
    *,
    attr_path: str | Path | None = None,
    ohe_path: str | Path | None = None,
    attr_bw: str | Path | None = None,
    fasta_path: str | Path | None = None,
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
    seqlet_offset: int | None = None,
    seqlet_window: int | None = None,
    metaplot_flank: int = 100,
    metaplot_max_hits: int = 5000,
    signal_label: str | None = None,
    tsv_dir: str | Path | None = None,
    n_jobs: int = 4,
    verbose: bool = False,
) -> None:
    """Generate a self-contained Fi-NeMo-style HTML QC report from hmmmph annotations."""
    t_total = time.perf_counter()
    t0 = time.perf_counter()
    hits_by_seq = load_annotations(annotations_path)
    (
        alphas_by_motif,
        posteriors_by_motif,
        occupancies_by_motif,
        strands_pos_by_motif,
        seqs_by_motif,
        hits_per_seq_by_motif,
        total_hits_per_seq_map,
        decoded_len_by_motif,
        all_seq_ids,
    ) = _collect_annotation_stats(hits_by_seq)
    has_posteriors = bool(posteriors_by_motif)
    n_parsed_hits = sum(len(v) for v in alphas_by_motif.values())
    _log_report(verbose, f"parsed {n_parsed_hits} hits across {len(all_seq_ids)} seqs", t0)

    t0 = time.perf_counter()
    motifs_raw = load_motifs(motifs_path, pattern_groups=pattern_groups)
    seqlet_counts = load_seqlet_counts(motifs_path, pattern_groups=pattern_groups)
    contrib_scores = load_contrib_scores(motifs_path, pattern_groups=pattern_groups)
    _log_report(verbose, f"loaded {len(motifs_raw)} motifs from {motifs_path}", t0)

    has_npz_attr = attr_path is not None or ohe_path is not None
    has_bw_attr = attr_bw is not None or fasta_path is not None
    if has_npz_attr and has_bw_attr:
        raise ValueError("Provide either --attr/--ohe or --attr-bw/--fasta, not both")
    if has_npz_attr and (attr_path is None or ohe_path is None):
        raise ValueError("Provide both --attr and --ohe together for attribution QC")
    if has_bw_attr and (attr_bw is None or fasta_path is None):
        raise ValueError("Provide both --attr-bw and --fasta together for BigWig attribution QC")
    if seqlet_offset is not None and seqlet_window is not None:
        raise ValueError("Provide either seqlet_offset or seqlet_window, not both")
    if seqlet_window is not None and seqlet_window <= 0:
        raise ValueError(f"seqlet_window must be positive; got {seqlet_window}")

    eval_report: EvalReport | None = None
    empirical_hit_cwms: dict[str, np.ndarray] = {}
    eval_seq_ids: list[str] | None = None
    inferred_crop_offset = 0
    cached_reg_intervals: dict[str, tuple[str, int]] | None = None
    trimmed_motifs = motifs_raw
    trim_spans: dict[str, tuple[int, int]] | None = None

    if has_npz_attr or has_bw_attr:
        t0 = time.perf_counter()
        if has_bw_attr:
            assert attr_bw is not None and fasta_path is not None
            cached_reg_intervals, bw_window_len, inferred_crop_offset = (
                resolve_bigwig_region_layout(
                    regions_npz=regions_npz,
                    regions_bed=regions_bed,
                    region_width=region_width,
                    crop_width=crop_width,
                    crop_offset=crop_offset,
                )
            )
            attr_batch = load_attribution_batch_from_bigwig(
                attr_bw,
                fasta_path,
                cached_reg_intervals,
                window_len=bw_window_len,
                crop_offset=inferred_crop_offset,
                indices=indices,
                max_examples=max_sequences,
                n_jobs=n_jobs,
            )
        else:
            assert attr_path is not None and ohe_path is not None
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
        _log_report(verbose, f"loaded {attr_batch.n_sequences} attr maps", t0)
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
        if seqlet_offset is not None:
            resolved_seqlet_offset = int(seqlet_offset)
        elif seqlet_window is not None:
            resolved_seqlet_offset = (attr_batch.seq_len - int(seqlet_window)) // 2
        else:
            resolved_seqlet_offset = 0

        seqlets = load_seqlet_intervals(
            motifs_path,
            pattern_groups=pattern_groups,
            trim_spans=trim_spans,
            allowed_seq_ids=set(eval_seq_ids),
            seqlet_offset=resolved_seqlet_offset,
            max_len=attr_batch.seq_len,
        )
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
        _log_report(verbose, f"evaluated QC & empirical Hit CWMs ({len(seqlets)} seqlets)", t0)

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
        if cached_reg_intervals is not None:
            reg_intervals = cached_reg_intervals
        elif regions_npz is not None:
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
    if signal_npz is not None or has_bw:
        total_mp_hits = sum(mp.n_hits_used for mp in metaplots.values())
        _log_report(
            verbose, f"computed {len(metaplots)} metaplots ({total_mp_hits} sampled hits)", t0
        )

    t_plots = time.perf_counter()
    has_metaplots = bool(metaplots)
    any_mp = next(iter(metaplots.values()), None)
    metaplot_stranded = any_mp.stranded if any_mp is not None else False
    metaplot_mode_label = "Stranded" if metaplot_stranded else "Unstranded"
    resolved_signal_label = signal_label or (
        "Mean signal (+ sense / − antisense)" if metaplot_stranded else "Mean signal"
    )

    n_seqs_annotated = len(all_seq_ids)
    total_seqs = n_seqs_total if n_seqs_total is not None else n_seqs_annotated
    total_annotations = sum(len(v) for v in alphas_by_motif.values())
    annotations_per_seq = total_annotations / total_seqs if total_seqs else 0.0
    total_seqlets = sum(seqlet_counts.values())
    overall_hits_per_seqlet = total_annotations / total_seqlets if total_seqlets else 0.0

    summary_rows = _build_summary_rows(
        motifs_raw,
        trimmed_motifs,
        contrib_scores,
        alphas_by_motif,
        posteriors_by_motif,
        occupancies_by_motif,
        strands_pos_by_motif,
        seqs_by_motif,
        hits_per_seq_by_motif,
        decoded_len_by_motif,
        seqlet_counts,
        total_seqs,
        eval_report,
        empirical_hit_cwms,
        metaplots,
        resolved_signal_label,
    )

    scatter_b64 = (
        _hit_vs_seqlet_scatter_b64(
            [r["name"] for r in summary_rows],
            [r["hit_count"] for r in summary_rows],
            [r["seqlet_count"] for r in summary_rows],
        )
        if total_seqlets > 0
        else ""
    )

    density_counts = list(total_hits_per_seq_map.values())
    if total_seqs > len(density_counts):
        density_counts.extend([0] * (total_seqs - len(density_counts)))
    hit_density_b64 = _hit_density_hist_b64(density_counts) if density_counts else ""
    qc_scatter_b64 = _qc_recall_vs_cwm_scatter_b64(summary_rows) if eval_report is not None else ""

    motif_names = [m.name for m in motifs_raw]
    cooccurrence_b64 = _compute_cooccurrence_b64(motif_names, all_seq_ids, seqs_by_motif)
    _log_report(verbose, f"rendered {len(summary_rows)} motif cards & global plots", t_plots)

    if tsv_dir is not None:
        t0 = time.perf_counter()
        ordered_seq_ids = eval_seq_ids if eval_seq_ids is not None else sorted(all_seq_ids)
        _write_companion_tsvs(
            Path(tsv_dir),
            summary_rows,
            motif_names,
            hits_per_seq_by_motif,
            ordered_seq_ids,
            has_posteriors=has_posteriors,
        )
        _log_report(verbose, f"wrote companion TSVs to {tsv_dir}", t0)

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

    html_src = (
        importlib_resources.files(__package__ or "hmmmph.report")
        .joinpath("template.html")
        .read_text(encoding="utf-8")
    )
    html = Template(html_src).render(
        date=_date.today().isoformat(),
        n_motifs=len(motifs_raw),
        n_seqs_total=total_seqs,
        total_annotations=total_annotations,
        n_seqs_annotated=n_seqs_annotated,
        annotations_per_seq=annotations_per_seq,
        total_seqlets=total_seqlets,
        overall_hits_per_seqlet=overall_hits_per_seqlet,
        has_eval=(eval_report is not None),
        eval_summary=eval_summary,
        has_posteriors=has_posteriors,
        has_metaplots=has_metaplots,
        metaplot_mode_label=metaplot_mode_label,
        metaplot_flank=metaplot_flank,
        scatter_b64=scatter_b64,
        hit_density_b64=hit_density_b64,
        qc_scatter_b64=qc_scatter_b64,
        summary_rows=summary_rows,
        cooccurrence_b64=cooccurrence_b64,
        motif_details=summary_rows,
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

"""Full motif-calling evaluation suite orchestrating recall, R^2, CWM similarity, and buckets."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from hmmmph.eval.metrics import evaluate_fragmentation, evaluate_seqlet_recall
from hmmmph.eval.reconstruction import _evaluate_recon_and_cwms
from hmmmph.eval.types import (
    BucketSummary,
    EvalReport,
    PerMotifEval,
    _resolve_seq_ids,
)
from hmmmph.types import Annotation, AttributionBatch, AttributionMap, Motif, SeqletInterval


def evaluate_annotations(
    hits_by_seq: dict[str, list[Annotation]],
    attr_maps: list[AttributionMap] | AttributionBatch,
    motifs: list[Motif],
    seqlets: list[SeqletInterval] | None = None,
    *,
    sequence_ids: list[str] | None = None,
    min_overlap_frac: float = 0.5,
    refit_alpha: bool = False,
) -> EvalReport:
    """Run the full QC evaluation suite on a set of motif calls."""
    fwd_motifs = [m for m in motifs if m.strand == "+"] or list(motifs)
    seq_ids = _resolve_seq_ids(attr_maps, sequence_ids)
    if isinstance(attr_maps, AttributionBatch):
        n_seqs = attr_maps.n_sequences
        total_bp = n_seqs * attr_maps.seq_len
    else:
        n_seqs = len(attr_maps)
        total_bp = sum(am.length for am in attr_maps)

    seq_id_set = set(seq_ids)
    filtered_hits = {sid: hits_by_seq.get(sid, []) for sid in seq_ids}
    total_hits = sum(len(v) for v in filtered_hits.values())

    seqlets_in_scope = (
        [sq for sq in seqlets if sq.sequence_id in seq_id_set] if seqlets is not None else []
    )

    recall = evaluate_seqlet_recall(
        filtered_hits, seqlets_in_scope, min_overlap_frac=min_overlap_frac
    )
    recon, cwm_sim = _evaluate_recon_and_cwms(
        filtered_hits,
        attr_maps,
        fwd_motifs,
        sequence_ids=seq_ids,
        refit_alpha=refit_alpha,
        compute_recon=True,
        compute_cwm=True,
    )
    assert recon is not None and cwm_sim is not None
    frag = evaluate_fragmentation(filtered_hits)

    hits_per_motif: dict[str, list[float]] = defaultdict(list)
    for anns in filtered_hits.values():
        for a in anns:
            hits_per_motif[a.motif_name].append(a.alpha)

    per_motif_rows: list[PerMotifEval] = []
    bucket_acc: dict[str, dict[str, float]] = {
        b: dict(
            n_motifs=0,
            n_hits=0,
            n_seqlets=0,
            rec_num=0.0,
            str_num=0.0,
            cp_num=0.0,
            cp_den=0.0,
            ch_num=0.0,
            ch_den=0.0,
        )
        for b in ("short", "medium", "long")
    }

    for m in fwd_motifs:
        alphas = hits_per_motif.get(m.name, [])
        n_hits = len(alphas)
        n_sq = recall.per_motif_seqlets.get(m.name, 0)
        bkt = "short" if m.length <= 5 else ("medium" if m.length <= 10 else "long")
        r_val = recall.per_motif_recall.get(m.name, float("nan"))
        sr_val = recall.per_motif_strand_recall.get(m.name, float("nan"))
        ar_val = recall.per_motif_any_recall.get(m.name, float("nan"))
        off_val = recall.per_motif_center_offset.get(m.name, float("nan"))
        cp = cwm_sim.per_motif_cos_proj.get(m.name, float("nan"))
        ch = cwm_sim.per_motif_cos_hyp.get(m.name, float("nan"))
        hs = n_hits / n_sq if n_sq > 0 else (float("inf") if n_hits else 0.0)

        per_motif_rows.append(
            PerMotifEval(
                motif_name=m.name,
                length=m.length,
                length_bucket=bkt,
                n_hits=n_hits,
                n_seqlets=n_sq,
                hits_per_seqlet=hs,
                seqlet_recall=r_val,
                strand_recall=sr_val,
                any_motif_recall=ar_val,
                median_center_offset=off_val,
                cwm_cos_proj=cp,
                cwm_cos_hyp=ch,
                mean_alpha=float(np.mean(alphas)) if alphas else float("nan"),
            )
        )

        acc = bucket_acc[bkt]
        acc["n_motifs"] += 1
        acc["n_hits"] += n_hits
        acc["n_seqlets"] += n_sq
        if n_sq > 0 and np.isfinite(r_val):
            acc["rec_num"] += r_val * n_sq
        if n_sq > 0 and np.isfinite(sr_val):
            acc["str_num"] += sr_val * n_sq
        if n_hits > 0 and np.isfinite(cp):
            acc["cp_num"] += cp * n_hits
            acc["cp_den"] += n_hits
        if n_hits > 0 and np.isfinite(ch):
            acc["ch_num"] += ch * n_hits
            acc["ch_den"] += n_hits

    by_bucket: dict[str, BucketSummary] = {}
    for bkt, acc in bucket_acc.items():
        n_sq = int(acc["n_seqlets"])
        n_h = int(acc["n_hits"])
        by_bucket[bkt] = BucketSummary(
            n_motifs=int(acc["n_motifs"]),
            n_hits=n_h,
            n_seqlets=n_sq,
            hits_per_seqlet=n_h / n_sq if n_sq > 0 else (float("inf") if n_h else 0.0),
            seqlet_recall=acc["rec_num"] / n_sq if n_sq > 0 else float("nan"),
            strand_recall=acc["str_num"] / n_sq if n_sq > 0 else float("nan"),
            weighted_cwm_cos_proj=(
                acc["cp_num"] / acc["cp_den"] if acc["cp_den"] > 0 else float("nan")
            ),
            weighted_cwm_cos_hyp=(
                acc["ch_num"] / acc["ch_den"] if acc["ch_den"] > 0 else float("nan")
            ),
        )

    return EvalReport(
        total_hits=total_hits,
        n_sequences=n_seqs,
        hits_per_seq=total_hits / n_seqs if n_seqs else 0.0,
        hits_per_kb=1000.0 * total_hits / total_bp if total_bp else 0.0,
        seqlet_recall=recall,
        reconstruction=recon,
        cwm_similarity=cwm_sim,
        fragmentation=frag,
        by_length_bucket=by_bucket,
        per_motif=per_motif_rows,
    )

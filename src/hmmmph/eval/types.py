"""Evaluation summary dataclasses and shared helper utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hmmmph.types import AttributionBatch, AttributionMap


def _length_bucket(length: int) -> str:
    if length <= 5:
        return "short"
    if length <= 10:
        return "medium"
    return "long"


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return float("nan")
    return float(np.sum(a * b) / (na * nb))


def _overlap_bp(s1: int, e1: int, s2: int, e2: int) -> int:
    return max(0, min(e1, e2) - max(s1, s2))


def _resolve_seq_ids(
    attr_maps: list[AttributionMap] | AttributionBatch,
    sequence_ids: list[str] | None,
) -> list[str]:
    """Resolve sequence IDs for either an :class:`AttributionBatch` or list of maps."""
    if sequence_ids is not None:
        return list(sequence_ids)
    if isinstance(attr_maps, AttributionBatch):
        return attr_maps.sequence_ids or [str(i) for i in range(attr_maps.n_sequences)]
    return [str(i) for i in range(len(attr_maps))]


@dataclass(frozen=True)
class PerMotifEval:
    motif_name: str
    length: int
    length_bucket: str
    n_hits: int
    n_seqlets: int
    hits_per_seqlet: float
    seqlet_recall: float
    strand_recall: float
    any_motif_recall: float
    median_center_offset: float
    cwm_cos_proj: float
    cwm_cos_hyp: float
    mean_alpha: float


@dataclass(frozen=True)
class SeqletRecallSummary:
    total_seqlets: int
    matched_motif: int
    matched_strand: int
    matched_any: int
    recall: float
    strand_recall: float
    any_motif_recall: float
    median_center_offset: float
    per_motif_seqlets: dict[str, int]
    per_motif_recall: dict[str, float]
    per_motif_strand_recall: dict[str, float]
    per_motif_any_recall: dict[str, float]
    per_motif_center_offset: dict[str, float]


@dataclass(frozen=True)
class ReconstructionSummary:
    global_r2_proj: float
    median_seq_r2_proj: float
    global_corr_proj: float
    global_r2_hyp: float
    median_seq_r2_hyp: float
    global_corr_hyp: float


@dataclass(frozen=True)
class CWMSimilaritySummary:
    macro_cos_proj: float
    weighted_cos_proj: float
    macro_cos_hyp: float
    weighted_cos_hyp: float
    per_motif_cos_proj: dict[str, float]
    per_motif_cos_hyp: dict[str, float]
    empirical_hit_cwms_proj: dict[str, np.ndarray] | None = None


@dataclass(frozen=True)
class FragmentationSummary:
    total_hits: int
    overlapping_pairs_total: int
    overlapping_pairs_same_motif: int
    frac_hits_overlapping: float
    tight_same_motif_pairs: int


@dataclass(frozen=True)
class BucketSummary:
    n_motifs: int
    n_hits: int
    n_seqlets: int
    hits_per_seqlet: float
    seqlet_recall: float
    strand_recall: float
    weighted_cwm_cos_proj: float
    weighted_cwm_cos_hyp: float


@dataclass(frozen=True)
class EvalReport:
    total_hits: int
    n_sequences: int
    hits_per_seq: float
    hits_per_kb: float
    seqlet_recall: SeqletRecallSummary
    reconstruction: ReconstructionSummary
    cwm_similarity: CWMSimilaritySummary
    fragmentation: FragmentationSummary
    by_length_bucket: dict[str, BucketSummary]
    per_motif: list[PerMotifEval]

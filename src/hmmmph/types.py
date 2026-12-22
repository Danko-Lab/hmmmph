"""Data types used to represent motifs, attribution maps, and motif instances."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Nucleotide index convention used throughout the package.
BASE_INDEX: dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3}
INDEX_BASE: dict[int, str] = {v: k for k, v in BASE_INDEX.items()}


@dataclass
class Motif:
    """A transcription factor binding motif with its PWM and attribution template.

    Attributes
    ----------
    name:
        Motif identifier (e.g. "GATA1_pos" from TFModisco).
    pwm:
        Position weight matrix, shape (4, L). Rows correspond to bases in
        BASE_INDEX order (A/C/G/T); columns to motif positions. Each column
        sums to 1.
    mean_hyp_contrib:
        Mean hypothetical contribution seqlet from TFModisco, shape (4, L).
        Entry [b, j] is the mean attribution that would be observed at motif
        position j if base b were present, averaged across all seqlets assigned
        to this pattern. Used directly as the emission template F_m.
    strand:
        Motif orientation, either ``"+"`` (forward, default) or ``"-"``
        (reverse complement).
    n_seqlets:
        Optional number of TFModisco seqlets supporting this motif. Used when
        applying Dirichlet pseudocount smoothing to the PWM or seqlet-weighted
        transition priors.
    contrib_scores:
        Optional mean actual (OHE-projected) contribution score matrix from
        TFModisco, shape (4, L). Used by ``projected`` and ``hybrid``
        attribution modes; falls back to ``pwm * mean_hyp_contrib`` when absent.
    """

    name: str
    pwm: np.ndarray  # (4, L)
    mean_hyp_contrib: np.ndarray  # (4, L)
    strand: str = "+"
    n_seqlets: int | None = None
    contrib_scores: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.pwm.ndim != 2 or self.pwm.shape[0] != 4:
            raise ValueError(f"pwm must have shape (4, L), got {self.pwm.shape}")
        if self.mean_hyp_contrib.shape != self.pwm.shape:
            raise ValueError(
                f"mean_hyp_contrib shape {self.mean_hyp_contrib.shape} "
                f"must match pwm shape {self.pwm.shape}"
            )
        if self.contrib_scores is not None and self.contrib_scores.shape != self.pwm.shape:
            raise ValueError(
                f"contrib_scores shape {self.contrib_scores.shape} "
                f"must match pwm shape {self.pwm.shape}"
            )
        if self.strand not in ("+", "-"):
            raise ValueError(f"strand must be '+' or '-', got {self.strand!r}")
        if self.n_seqlets is not None and self.n_seqlets < 0:
            raise ValueError(f"n_seqlets must be non-negative, got {self.n_seqlets}")

    @property
    def length(self) -> int:
        return self.pwm.shape[1]

    @property
    def cwm_sq_norm(self) -> float:
        """Frobenius squared norm of the CWM template: ||mean_hyp_contrib||²_F."""
        return float((self.mean_hyp_contrib**2).sum())

    @property
    def cwm_contrib(self) -> np.ndarray:
        """Projected contribution template (4, L): ``contrib_scores`` or fallback."""
        if self.contrib_scores is not None:
            return self.contrib_scores
        return self.pwm * self.mean_hyp_contrib

    def reverse_complement(self) -> Motif:
        """Return the reverse-complement copy of this motif.

        Because ``BASE_INDEX`` orders rows as A=0, C=1, G=2, T=3, reversing
        both axes (``[::-1, ::-1]``) swaps A↔T and C↔G while reversing motif
        columns.
        """
        flipped_strand = "-" if self.strand == "+" else "+"
        rc_contrib = (
            self.contrib_scores[::-1, ::-1].copy() if self.contrib_scores is not None else None
        )
        return Motif(
            name=self.name,
            pwm=self.pwm[::-1, ::-1].copy(),
            mean_hyp_contrib=self.mean_hyp_contrib[::-1, ::-1].copy(),
            strand=flipped_strand,
            n_seqlets=self.n_seqlets,
            contrib_scores=rc_contrib,
        )


def reverse_complement_motif(motif: Motif) -> Motif:
    """Return the reverse-complement copy of *motif*."""
    return motif.reverse_complement()


def expand_revcomp_motifs(motifs: list[Motif]) -> list[Motif]:
    """Expand a motif list by interleaving each motif with its reverse complement.

    For each motif ``m`` in *motifs*, emits ``[m, m.reverse_complement()]``.
    Because each parent motif expands into two adjacent entries, any per-motif
    array ``arr`` of shape ``(K,)`` aligns via ``np.repeat(arr, 2)``.
    """
    expanded: list[Motif] = []
    for motif in motifs:
        expanded.append(motif)
        expanded.append(motif.reverse_complement())
    return expanded


@dataclass
class AttributionMap:
    """A single attribution map produced by a sequence-to-function model.

    Attributes
    ----------
    sequence:
        DNA string of length N using characters A/C/G/T (uppercase).
    attributions:
        Attribution scores, shape (4, N). All four channels are stored at
        every position, including hypothetical attributions for non-observed
        bases. Entry [b, i] is the attribution for base b at position i.
        For the observed base at position i (BASE_INDEX[sequence[i]]), this
        is the actual attribution; for the other three bases it is the
        hypothetical (counterfactual) attribution.
    """

    sequence: str
    attributions: np.ndarray  # (4, N)

    def __post_init__(self) -> None:
        if self.attributions.ndim != 2 or self.attributions.shape[0] != 4:
            raise ValueError(f"attributions must have shape (4, N), got {self.attributions.shape}")
        if self.attributions.shape[1] != len(self.sequence):
            raise ValueError(
                f"attributions length {self.attributions.shape[1]} "
                f"does not match sequence length {len(self.sequence)}"
            )

    @property
    def length(self) -> int:
        return len(self.sequence)

    def base_indices(self) -> np.ndarray:
        """Return the integer index of the observed base at each position.

        Returns an int array of shape (N,) with values in [0, 3].
        """
        return np.array([BASE_INDEX[b] for b in self.sequence], dtype=np.intp)

    def observed_attributions(self) -> np.ndarray:
        """Return the actual (non-hypothetical) attribution at each position.

        Returns a float array of shape (N,) containing attributions[base_idx, i]
        for each position i.
        """
        idx = self.base_indices()
        return self.attributions[idx, np.arange(self.length)]


@dataclass
class Annotation:
    """A single motif instance identified in an attribution map.

    Attributes
    ----------
    motif_name:
        Name of the matched motif (matches Motif.name).
    start:
        Start position (inclusive) in the attribution map, 0-based.
    end:
        End position (exclusive) in the attribution map. The matched window
        is sequence[start:end] with length equal to Motif.length.
    alpha:
        Estimated amplitude scaling factor for this instance. The expected
        attribution at motif position j is alpha * F_m[:, j].
    log_score:
        Log emission score at the MLE alpha, summed over all positions in
        the window.
    strand:
        Matched motif orientation, ``"+"`` or ``"-"``.
    """

    motif_name: str
    start: int
    end: int
    alpha: float
    log_score: float
    strand: str = "+"

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be greater than start ({self.start})")
        if self.strand not in ("+", "-"):
            raise ValueError(f"strand must be '+' or '-', got {self.strand!r}")


@dataclass(frozen=True)
class SeqletInterval:
    """A single TFModisco seqlet coordinate interval in sequence coordinates.

    Attributes
    ----------
    sequence_id:
        Stringified example index (matching ``hmmmph annotate`` output).
    motif_name:
        Canonical motif name (e.g. ``"pos_pattern_0"``).
    start:
        0-based start coordinate (inclusive) in the attribution map.
    end:
        0-based end coordinate (exclusive) in the attribution map.
    strand:
        ``"+"`` if ``is_revcomp`` is False, ``"-"`` if True.
    """

    sequence_id: str
    motif_name: str
    start: int
    end: int
    strand: str = "+"

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be greater than start ({self.start})")
        if self.strand not in ("+", "-"):
            raise ValueError(f"strand must be '+' or '-', got {self.strand!r}")

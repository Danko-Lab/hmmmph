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
    """

    name: str
    pwm: np.ndarray  # (4, L)
    mean_hyp_contrib: np.ndarray  # (4, L)

    def __post_init__(self) -> None:
        if self.pwm.ndim != 2 or self.pwm.shape[0] != 4:
            raise ValueError(f"pwm must have shape (4, L), got {self.pwm.shape}")
        if self.mean_hyp_contrib.shape != self.pwm.shape:
            raise ValueError(
                f"mean_hyp_contrib shape {self.mean_hyp_contrib.shape} "
                f"must match pwm shape {self.pwm.shape}"
            )

    @property
    def length(self) -> int:
        return self.pwm.shape[1]

    @property
    def cwm_sq_norm(self) -> float:
        """Frobenius squared norm of the CWM template: ||mean_hyp_contrib||²_F."""
        return float((self.mean_hyp_contrib**2).sum())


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
    """

    motif_name: str
    start: int
    end: int
    alpha: float
    log_score: float

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be greater than start ({self.start})")

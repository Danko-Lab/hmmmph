"""Data types used to represent motifs, attribution maps, and motif instances."""

from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np

# Nucleotide index convention used throughout the package.
BASE_INDEX: dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3}
INDEX_BASE: dict[int, str] = {v: k for k, v in BASE_INDEX.items()}
_ASCII_TO_BASE = np.full(128, -1, dtype=np.int8)
for _ch, _idx in BASE_INDEX.items():
    _ASCII_TO_BASE[ord(_ch)] = _idx
_INDEX_TO_ASCII = np.frombuffer(b"ACGT", dtype="S1")

# 256x4 lookup table: counts of A/C/G/T in each 2-bit packed byte (4 bases/byte).
_PACKED_BYTE_COUNTS = np.zeros((256, 4), dtype=np.int64)
for _bv in range(256):
    for _shift in (0, 2, 4, 6):
        _PACKED_BYTE_COUNTS[_bv, (_bv >> _shift) & 3] += 1


@numba.njit(cache=True, nogil=True)
def unpack_bases_2bit_1d(
    packed_row: np.ndarray,
    seq_len: int,
    out: np.ndarray,
) -> None:
    """Unpack one 2-bit packed DNA row (4 bases/byte) into ``out[:seq_len]``."""
    full_bytes = seq_len >> 2
    for b_idx in range(full_bytes):
        byte_val = packed_row[b_idx]
        pos = b_idx << 2
        out[pos] = byte_val & 3
        out[pos + 1] = (byte_val >> 2) & 3
        out[pos + 2] = (byte_val >> 4) & 3
        out[pos + 3] = (byte_val >> 6) & 3
    rem = seq_len & 3
    if rem:
        byte_val = packed_row[full_bytes]
        pos = full_bytes << 2
        for r in range(rem):
            out[pos + r] = (byte_val >> (r << 1)) & 3


def pack_bases_2bit(base_indices: np.ndarray) -> np.ndarray:
    """Pack base indices (0..3) along the last axis into 2-bit bytes (4 bases/byte)."""
    arr = np.asarray(base_indices, dtype=np.uint8)
    seq_len = int(arr.shape[-1])
    n_bytes = (seq_len + 3) >> 2
    if seq_len == 0:
        return np.empty((*arr.shape[:-1], 0), dtype=np.uint8)
    pad = (4 - (seq_len & 3)) & 3
    if pad:
        pad_shape = (*arr.shape[:-1], pad)
        arr = np.concatenate([arr, np.zeros(pad_shape, dtype=np.uint8)], axis=-1)
    grouped = arr.reshape((*arr.shape[:-1], n_bytes, 4))
    packed = (
        grouped[..., 0]
        | (grouped[..., 1] << np.uint8(2))
        | (grouped[..., 2] << np.uint8(4))
        | (grouped[..., 3] << np.uint8(6))
    )
    return np.ascontiguousarray(packed, dtype=np.uint8)


def unpack_bases_2bit(packed: np.ndarray, seq_len: int) -> np.ndarray:
    """Unpack 2-bit packed DNA bytes ``(..., ceil(N/4))`` back to ``(..., N)`` uint8."""
    arr = np.asarray(packed, dtype=np.uint8)
    if seq_len == 0:
        return np.empty((*arr.shape[:-1], 0), dtype=np.uint8)
    out = np.empty((*arr.shape[:-1], arr.shape[-1], 4), dtype=np.uint8)
    out[..., 0] = arr & np.uint8(3)
    out[..., 1] = (arr >> np.uint8(2)) & np.uint8(3)
    out[..., 2] = (arr >> np.uint8(4)) & np.uint8(3)
    out[..., 3] = (arr >> np.uint8(6)) & np.uint8(3)
    return np.ascontiguousarray(out.reshape((*arr.shape[:-1], arr.shape[-1] * 4))[..., :seq_len])


def count_bases_2bit(packed: np.ndarray, seq_len: int) -> np.ndarray:
    """Count A/C/G/T occurrences across 2-bit packed ``(n, ceil(N/4))`` bytes in O(n*N/4)."""
    if packed.size == 0 or seq_len == 0:
        return np.zeros(4, dtype=np.float64)
    full_bytes = seq_len >> 2
    rem = seq_len & 3
    counts = np.zeros(4, dtype=np.int64)
    if full_bytes > 0:
        hist = np.bincount(packed[:, :full_bytes].ravel(), minlength=256)
        counts += hist @ _PACKED_BYTE_COUNTS
    if rem > 0:
        tail = packed[:, full_bytes]
        for r in range(rem):
            bases = (tail >> np.uint8(r << 1)) & np.uint8(3)
            counts += np.bincount(bases, minlength=4)
    return counts.astype(np.float64)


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
        if not self.sequence:
            return np.empty(0, dtype=np.intp)
        try:
            raw = np.frombuffer(self.sequence.encode("ascii"), dtype=np.uint8)
        except UnicodeEncodeError as exc:
            raise KeyError(str(exc)) from exc
        idx = _ASCII_TO_BASE[raw]
        if (idx < 0).any():
            bad = self.sequence[int(np.flatnonzero(idx < 0)[0])]
            raise KeyError(bad)
        return idx.astype(np.intp, copy=False)

    def observed_attributions(self) -> np.ndarray:
        """Return the actual (non-hypothetical) attribution at each position.

        Returns a float array of shape (N,) containing attributions[base_idx, i]
        for each position i.
        """
        idx = self.base_indices()
        return self.attributions[idx, np.arange(self.length)]


class AttributionBatch:
    """Memory-efficient contiguous batch of equal-length attribution maps.

    Stores all sequences in either a dense ``(n, 4, N)`` ``float32`` attribution
    array or a compact scalar projected ``(n, N)`` ``float32`` array (4× smaller
    when only observed-base scores are needed) alongside a 2-bit byte-packed
    ``(n, ceil(N/4))`` ``uint8`` DNA array (4 bases per byte; A=0, C=1, G=2, T=3).

    Callers may pass either ``packed_bases`` (already 2-bit packed) or
    unpacked ``base_indices`` ``(n, N)`` (automatically byte-packed).
    """

    def __init__(
        self,
        attributions: np.ndarray,
        base_indices: np.ndarray | None = None,
        sequence_ids: list[str] | None = None,
        packed_bases: np.ndarray | None = None,
    ) -> None:
        if attributions.ndim == 3 and attributions.shape[1] == 4:
            n, _, seq_len = attributions.shape
        elif attributions.ndim == 2:
            n, seq_len = attributions.shape
        else:
            raise ValueError(
                f"attributions must have shape (n, 4, N) or (n, N), got {attributions.shape}"
            )
        self.attributions = attributions
        expected_bytes = (seq_len + 3) >> 2

        if packed_bases is not None:
            pb = np.ascontiguousarray(packed_bases, dtype=np.uint8)
            if pb.shape != (n, expected_bytes):
                raise ValueError(
                    f"packed_bases shape {pb.shape} must match ({n}, {expected_bytes})"
                )
            self.packed_bases: np.ndarray = pb
        elif base_indices is not None:
            bi = np.asarray(base_indices, dtype=np.uint8)
            if bi.shape != (n, seq_len):
                raise ValueError(f"base_indices shape {bi.shape} must match ({n}, {seq_len})")
            self.packed_bases = pack_bases_2bit(bi)
        else:
            raise ValueError("Provide either packed_bases or base_indices")

        self._unpacked_base_indices: np.ndarray | None = None

        if sequence_ids is None:
            self.sequence_ids: list[str] = [str(i) for i in range(n)]
        elif len(sequence_ids) != n:
            raise ValueError(f"sequence_ids length {len(sequence_ids)} must match n={n}")
        else:
            self.sequence_ids = sequence_ids

    @property
    def is_projected_scalar(self) -> bool:
        """True when attributions are stored compactly as 2-D ``(n, N)`` observed-base scalars."""
        return self.attributions.ndim == 2

    @property
    def base_indices(self) -> np.ndarray:
        """Return unpacked ``(n, N)`` ``uint8`` base indices (computed lazily)."""
        if self._unpacked_base_indices is None:
            self._unpacked_base_indices = unpack_bases_2bit(self.packed_bases, self.seq_len)
        return self._unpacked_base_indices

    def __len__(self) -> int:
        return int(self.attributions.shape[0])

    @property
    def n_sequences(self) -> int:
        return int(self.attributions.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.attributions.shape[-1])

    def base_indices_row(self, idx: int) -> np.ndarray:
        """Unpack a single sequence's base indices ``(N,)`` uint8."""
        assert self.packed_bases is not None
        out = np.empty(self.seq_len, dtype=np.uint8)
        unpack_bases_2bit_1d(self.packed_bases[idx], self.seq_len, out)
        return out

    def row_4ch(self, idx: int, base_buf: np.ndarray | None = None) -> np.ndarray:
        """Return sequence *idx* attributions as a ``(4, N)`` array (expanding 2-D scalars)."""
        if self.attributions.ndim == 3:
            return self.attributions[idx]
        seq_len = self.seq_len
        if base_buf is None:
            base_buf = self.base_indices_row(idx)
        out = np.zeros((4, seq_len), dtype=self.attributions.dtype)
        out[base_buf, np.arange(seq_len, dtype=np.int64)] = self.attributions[idx]
        return out

    def to_attribution_maps(self) -> list[AttributionMap]:
        """Materialize as a list of :class:`AttributionMap` objects."""
        out: list[AttributionMap] = []
        row_buf = np.empty(self.seq_len, dtype=np.uint8)
        assert self.packed_bases is not None
        for i in range(self.n_sequences):
            unpack_bases_2bit_1d(self.packed_bases[i], self.seq_len, row_buf)
            seq = _INDEX_TO_ASCII[row_buf].tobytes().decode("ascii")
            out.append(
                AttributionMap(
                    sequence=seq,
                    attributions=self.row_4ch(i, row_buf).astype(np.float64, copy=False),
                )
            )
        return out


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
    posterior_prob:
        Optional exact semi-Markov posterior probability
        ``P(motif m at [start, end) | X, S)`` in ``[0, 1]`` computed via
        forward–backward inference. ``None`` when posteriors were not requested.
    motif_occupancy:
        Optional mean per-position any-motif posterior occupancy across
        ``[start, end)`` in ``[posterior_prob, 1]`` (``1 - P(bg_quiet) - P(bg_active)``).
        Distinguishes motif-family/shift ambiguity (high occupancy, moderate
        ``posterior_prob``) from noise-vs-background ambiguity (both moderate).
    llr:
        Optional net log-likelihood ratio of this motif emission over the
        active background state across ``[start, end)`` (nats). Positive for
        hits that explain the window better than background.
    hit_cosine:
        Optional cosine similarity in ``[-1, 1]`` between the observed
        attribution window and the motif's CWM template.
    """

    motif_name: str
    start: int
    end: int
    alpha: float
    log_score: float
    strand: str = "+"
    posterior_prob: float | None = None
    motif_occupancy: float | None = None
    llr: float | None = None
    hit_cosine: float | None = None

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be greater than start ({self.start})")
        if self.strand not in ("+", "-"):
            raise ValueError(f"strand must be '+' or '-', got {self.strand!r}")
        if self.posterior_prob is not None and not (0.0 <= self.posterior_prob <= 1.0):
            raise ValueError(f"posterior_prob must be in [0, 1], got {self.posterior_prob}")
        if self.motif_occupancy is not None and not (0.0 <= self.motif_occupancy <= 1.0):
            raise ValueError(f"motif_occupancy must be in [0, 1], got {self.motif_occupancy}")
        if self.hit_cosine is not None and not (-1.0001 <= self.hit_cosine <= 1.0001):
            raise ValueError(f"hit_cosine must be in [-1, 1], got {self.hit_cosine}")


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


@dataclass(frozen=True)
class GenomicHit:
    """A motif instance projected onto 0-based half-open genomic coordinates."""

    chrom: str
    start: int
    end: int
    motif_name: str
    strand: str
    alpha: float
    log_score: float
    sequence_id: str
    rel_start: int
    rel_end: int
    peak_name: str = ""
    posterior_prob: float | None = None
    motif_occupancy: float | None = None
    llr: float | None = None
    hit_cosine: float | None = None

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be greater than start ({self.start})")
        if self.rel_end <= self.rel_start:
            raise ValueError(
                f"rel_end ({self.rel_end}) must be greater than rel_start ({self.rel_start})"
            )
        if self.strand not in ("+", "-"):
            raise ValueError(f"strand must be '+' or '-', got {self.strand!r}")
        if self.posterior_prob is not None and not (0.0 <= self.posterior_prob <= 1.0):
            raise ValueError(f"posterior_prob must be in [0, 1], got {self.posterior_prob}")
        if self.motif_occupancy is not None and not (0.0 <= self.motif_occupancy <= 1.0):
            raise ValueError(f"motif_occupancy must be in [0, 1], got {self.motif_occupancy}")
        if self.hit_cosine is not None and not (-1.0001 <= self.hit_cosine <= 1.0001):
            raise ValueError(f"hit_cosine must be in [-1, 1], got {self.hit_cosine}")

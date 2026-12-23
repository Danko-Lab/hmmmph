"""I/O helpers: TF-MoDISco HDF5, streaming attribution ``.npz``, annotations, and regions."""

from hmmmph.io.annotations import (
    load_annotations,
    load_finemo_hits,
    load_region_intervals,
    load_region_intervals_bed,
    load_region_starts,
    normalize_finemo_motif_name,
    write_annotations,
)
from hmmmph.io.modisco import (
    _sorted_pattern_keys,
    contribution_support_span,
    load_contrib_scores,
    load_motifs,
    load_seqlet_counts,
    load_seqlet_intervals,
    load_seqlet_windows,
    trim_motifs_by_contrib_scores,
)
from hmmmph.io.npz import (
    _compute_max_rows,
    _load_npz_array,
    _read_npy_header,
    _resolve_crop_bounds,
    is_projected_attribution_array,
    load_attribution_batch,
    load_attribution_maps,
    peek_npz_seq_len,
)

__all__ = [
    "_compute_max_rows",
    "_load_npz_array",
    "_read_npy_header",
    "_resolve_crop_bounds",
    "_sorted_pattern_keys",
    "contribution_support_span",
    "is_projected_attribution_array",
    "load_annotations",
    "load_attribution_batch",
    "load_attribution_maps",
    "load_contrib_scores",
    "load_finemo_hits",
    "load_motifs",
    "load_region_intervals",
    "load_region_intervals_bed",
    "load_region_starts",
    "load_seqlet_counts",
    "load_seqlet_intervals",
    "load_seqlet_windows",
    "normalize_finemo_motif_name",
    "peek_npz_seq_len",
    "trim_motifs_by_contrib_scores",
    "write_annotations",
]

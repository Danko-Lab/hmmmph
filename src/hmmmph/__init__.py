"""
hmmmph: Hidden Markov Model Motif Phinder.

Annotates attribution maps from sequence-to-function deep learning models
using a curated set of transcription factor binding motifs.
"""

from importlib.metadata import PackageNotFoundError, version

from hmmmph.emission import score_matrix
from hmmmph.io import (
    contribution_support_span,
    load_attribution_maps,
    load_motifs,
    load_seqlet_windows,
    trim_motifs_by_contrib_scores,
    write_annotations,
    write_hits,
    write_motif_data,
    write_parameters,
    write_run_outputs,
    write_summary,
)
from hmmmph.params import HMMParams, fit_sigma2, fit_sigma2_bg, make_trans_motif
from hmmmph.types import Annotation, AttributionMap, Motif
from hmmmph.viterbi import ViterbiDecoder, annotate, make_decoder_params, viterbi

__all__ = [
    "Annotation",
    "AttributionMap",
    "HMMParams",
    "Motif",
    "ViterbiDecoder",
    "annotate",
    "contribution_support_span",
    "fit_sigma2",
    "fit_sigma2_bg",
    "load_attribution_maps",
    "load_motifs",
    "load_seqlet_windows",
    "make_trans_motif",
    "make_decoder_params",
    "score_matrix",
    "trim_motifs_by_contrib_scores",
    "viterbi",
    "write_annotations",
    "write_hits",
    "write_motif_data",
    "write_parameters",
    "write_run_outputs",
    "write_summary",
    "__version__",
]

try:
    __version__ = version("hmmmph")
except PackageNotFoundError:
    __version__ = "unknown"

"""
hmmmph: Hidden Markov Model Motif Phinder.

Annotates attribution maps from sequence-to-function deep learning models
using a curated set of transcription factor binding motifs.
"""

from importlib.metadata import PackageNotFoundError, version

from hmmmph.emission import score_matrix
from hmmmph.io import load_attribution_maps, load_motifs, load_seqlet_windows, write_annotations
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
    "fit_sigma2",
    "fit_sigma2_bg",
    "load_attribution_maps",
    "load_motifs",
    "load_seqlet_windows",
    "make_trans_motif",
    "make_decoder_params",
    "score_matrix",
    "viterbi",
    "write_annotations",
    "__version__",
]

try:
    __version__ = version("hmmmph")
except PackageNotFoundError:
    __version__ = "unknown"

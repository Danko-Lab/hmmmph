"""
hmmmph: Hidden Markov Model Motif Phinder.

Annotates attribution maps from sequence-to-function deep learning models
using a curated set of transcription factor binding motifs.
"""

from importlib.metadata import PackageNotFoundError, version

from hmmmph.emission import score_matrix, smooth_pwm
from hmmmph.io import (
    contribution_support_span,
    is_projected_attribution_array,
    load_attribution_maps,
    load_motifs,
    load_seqlet_windows,
    trim_motifs_by_contrib_scores,
    write_annotations,
)
from hmmmph.params import (
    HMMParams,
    estimate_bg_freqs,
    fit_alpha_priors,
    fit_sigma2,
    fit_sigma2_bg,
    fit_student_t_scale,
    make_trans_motif,
    sample_bg_windows,
    sample_projected_bg_windows,
)
from hmmmph.types import (
    Annotation,
    AttributionMap,
    Motif,
    expand_revcomp_motifs,
    reverse_complement_motif,
)
from hmmmph.viterbi import ViterbiDecoder, annotate, make_decoder_params, viterbi

__all__ = [
    "Annotation",
    "AttributionMap",
    "HMMParams",
    "Motif",
    "ViterbiDecoder",
    "annotate",
    "contribution_support_span",
    "estimate_bg_freqs",
    "expand_revcomp_motifs",
    "fit_alpha_priors",
    "fit_sigma2",
    "fit_sigma2_bg",
    "fit_student_t_scale",
    "is_projected_attribution_array",
    "load_attribution_maps",
    "load_motifs",
    "load_seqlet_windows",
    "make_trans_motif",
    "make_decoder_params",
    "reverse_complement_motif",
    "sample_bg_windows",
    "sample_projected_bg_windows",
    "score_matrix",
    "smooth_pwm",
    "trim_motifs_by_contrib_scores",
    "viterbi",
    "write_annotations",
    "__version__",
]

try:
    __version__ = version("hmmmph")
except PackageNotFoundError:
    __version__ = "unknown"

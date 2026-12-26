"""
hmmmph: Hidden Markov Model Motif Phinder.

Annotates attribution maps from sequence-to-function deep learning models
using a curated set of transcription factor binding motifs.
"""

from importlib.metadata import PackageNotFoundError, version

from hmmmph.emission import score_matrix, smooth_pwm
from hmmmph.eval import (
    EvalReport,
    evaluate_annotations,
    evaluate_cwm_similarity,
    evaluate_fragmentation,
    evaluate_reconstruction,
    evaluate_seqlet_recall,
    make_null_attr_maps,
)
from hmmmph.io import (
    VALID_DEDUP_MODES,
    AnnotationWriter,
    contribution_support_span,
    deduplicate_genomic_hits,
    is_projected_attribution_array,
    iter_attribution_batches,
    iter_attribution_batches_from_bigwig,
    load_annotations,
    load_attribution_batch,
    load_attribution_batch_from_bigwig,
    load_attribution_maps,
    load_fasta_index,
    load_finemo_hits,
    load_motifs,
    load_region_intervals,
    load_region_intervals_bed,
    load_region_peak_names,
    load_seqlet_intervals,
    load_seqlet_windows,
    project_annotations_to_genome,
    trim_motifs_by_contrib_scores,
    write_annotations,
    write_genomic_hits_bed,
    write_genomic_hits_tsv,
)
from hmmmph.metaplot import (
    MotifMetaplot,
    compute_metaplots_from_array,
    compute_metaplots_from_bigwigs,
    load_signal_npz,
)
from hmmmph.params import (
    HMMParams,
    apply_sigma2_floor,
    estimate_bg_freqs,
    fit_active_bg_scale,
    fit_alpha_priors,
    fit_seqlet_coherence,
    fit_sigma2,
    fit_sigma2_bg,
    fit_student_t_scale,
    make_trans_motif,
    sample_bg_windows,
    sample_projected_bg_windows,
)
from hmmmph.report import write_report
from hmmmph.types import (
    Annotation,
    AttributionBatch,
    AttributionMap,
    GenomicHit,
    Motif,
    SeqletInterval,
    expand_revcomp_motifs,
    pack_bases_2bit,
    unpack_bases_2bit,
)
from hmmmph.viterbi import (
    ForwardBackwardResult,
    ViterbiDecoder,
    annotate,
    make_decoder_params,
    viterbi,
)

__all__ = [
    "Annotation",
    "AnnotationWriter",
    "AttributionBatch",
    "AttributionMap",
    "EvalReport",
    "ForwardBackwardResult",
    "GenomicHit",
    "HMMParams",
    "Motif",
    "MotifMetaplot",
    "SeqletInterval",
    "VALID_DEDUP_MODES",
    "ViterbiDecoder",
    "annotate",
    "apply_sigma2_floor",
    "compute_metaplots_from_array",
    "compute_metaplots_from_bigwigs",
    "contribution_support_span",
    "deduplicate_genomic_hits",
    "estimate_bg_freqs",
    "evaluate_annotations",
    "evaluate_cwm_similarity",
    "evaluate_fragmentation",
    "evaluate_reconstruction",
    "evaluate_seqlet_recall",
    "expand_revcomp_motifs",
    "fit_active_bg_scale",
    "fit_alpha_priors",
    "fit_seqlet_coherence",
    "fit_sigma2",
    "fit_sigma2_bg",
    "fit_student_t_scale",
    "is_projected_attribution_array",
    "iter_attribution_batches",
    "iter_attribution_batches_from_bigwig",
    "load_annotations",
    "load_attribution_batch",
    "load_attribution_batch_from_bigwig",
    "load_attribution_maps",
    "load_fasta_index",
    "load_finemo_hits",
    "load_motifs",
    "load_region_intervals",
    "load_region_intervals_bed",
    "load_region_peak_names",
    "load_seqlet_intervals",
    "load_seqlet_windows",
    "load_signal_npz",
    "make_decoder_params",
    "make_null_attr_maps",
    "make_trans_motif",
    "pack_bases_2bit",
    "project_annotations_to_genome",
    "sample_bg_windows",
    "sample_projected_bg_windows",
    "score_matrix",
    "smooth_pwm",
    "trim_motifs_by_contrib_scores",
    "unpack_bases_2bit",
    "viterbi",
    "write_annotations",
    "write_genomic_hits_bed",
    "write_genomic_hits_tsv",
    "write_report",
    "__version__",
]

try:
    __version__ = version("hmmmph")
except PackageNotFoundError:
    __version__ = "unknown"

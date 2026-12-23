"""Evaluation and benchmarking metrics for motif instance calling."""

from hmmmph.eval.metrics import (
    evaluate_fragmentation,
    evaluate_seqlet_recall,
    make_null_attr_maps,
)
from hmmmph.eval.reconstruction import evaluate_cwm_similarity, evaluate_reconstruction
from hmmmph.eval.suite import evaluate_annotations
from hmmmph.eval.types import (
    BucketSummary,
    CWMSimilaritySummary,
    EvalReport,
    FragmentationSummary,
    PerMotifEval,
    ReconstructionSummary,
    SeqletRecallSummary,
)

__all__ = [
    "BucketSummary",
    "CWMSimilaritySummary",
    "EvalReport",
    "FragmentationSummary",
    "PerMotifEval",
    "ReconstructionSummary",
    "SeqletRecallSummary",
    "evaluate_annotations",
    "evaluate_cwm_similarity",
    "evaluate_fragmentation",
    "evaluate_reconstruction",
    "evaluate_seqlet_recall",
    "make_null_attr_maps",
]

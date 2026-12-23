"""Semi-Markov Viterbi decoding for motif instance annotation."""

from hmmmph.viterbi.decoder import ViterbiDecoder, annotate, viterbi
from hmmmph.viterbi.dp import (
    _precompute_group_best,
    _precompute_group_best_motif,
    _viterbi_dp,
    _viterbi_dp_grouped,
    _viterbi_dp_two_state,
    _viterbi_dp_two_state_grouped,
)
from hmmmph.viterbi.params import (
    VALID_BACKGROUND_MODELS,
    ViterbiDecoderParams,
    _length_grouping_is_worthwhile,
    _two_state_log_transitions,
    make_decoder_params,
)

__all__ = [
    "_length_grouping_is_worthwhile",
    "_precompute_group_best",
    "_precompute_group_best_motif",
    "_two_state_log_transitions",
    "_viterbi_dp",
    "_viterbi_dp_grouped",
    "_viterbi_dp_two_state",
    "_viterbi_dp_two_state_grouped",
    "VALID_BACKGROUND_MODELS",
    "ViterbiDecoder",
    "ViterbiDecoderParams",
    "annotate",
    "make_decoder_params",
    "viterbi",
]

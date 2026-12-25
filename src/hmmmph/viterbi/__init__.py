"""Semi-Markov Viterbi decoding for motif instance annotation."""

from hmmmph.viterbi.decoder import ViterbiDecoder, annotate, viterbi
from hmmmph.viterbi.dp import (
    _precompute_group_best,
    _viterbi_dp,
    _viterbi_dp_grouped,
    _viterbi_dp_two_state,
    _viterbi_dp_two_state_grouped,
)
from hmmmph.viterbi.forward_backward import (
    VALID_DECODE_MODES,
    VALID_POSTERIOR_MODES,
    ForwardBackwardResult,
)
from hmmmph.viterbi.params import (
    VALID_BACKGROUND_MODELS,
    ViterbiDecoderParams,
    _two_state_log_transitions,
    make_decoder_params,
)

__all__ = [
    "_precompute_group_best",
    "_two_state_log_transitions",
    "_viterbi_dp",
    "_viterbi_dp_grouped",
    "_viterbi_dp_two_state",
    "_viterbi_dp_two_state_grouped",
    "ForwardBackwardResult",
    "VALID_BACKGROUND_MODELS",
    "VALID_DECODE_MODES",
    "VALID_POSTERIOR_MODES",
    "ViterbiDecoder",
    "ViterbiDecoderParams",
    "annotate",
    "make_decoder_params",
    "viterbi",
]

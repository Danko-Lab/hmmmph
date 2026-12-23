"""HTML report generation from hmmmph annotation results."""

from hmmmph.report.builder import write_report
from hmmmph.report.plots import (
    _abbrev,
    _cooccurrence_b64,
    _hit_density_hist_b64,
    _hit_vs_seqlet_scatter_b64,
)
from hmmmph.report.svg import (
    _alpha_hist_b64,
    _hits_per_seq_hist_b64,
    _logo_b64,
    _metaplot_b64,
    _trim_cwm,
)

__all__ = [
    "_abbrev",
    "_alpha_hist_b64",
    "_cooccurrence_b64",
    "_hit_density_hist_b64",
    "_hit_vs_seqlet_scatter_b64",
    "_hits_per_seq_hist_b64",
    "_logo_b64",
    "_metaplot_b64",
    "_trim_cwm",
    "write_report",
]

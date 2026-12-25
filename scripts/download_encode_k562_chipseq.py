"""Download pinned GRCh38 ENCODE K562 TF ChIP-seq IDR peaks and fold-change BigWigs.

Used by ``scripts/benchmark_orthogonal_chipseq.py`` to evaluate motif instances
called on K562 ATAC-seq, DNase-seq, and PRO-cap models against orthogonal
experimental TF binding evidence.

Example
-------
    uv run python scripts/download_encode_k562_chipseq.py \
        --output-dir /scratch/users/ayhe/encode_grammar_bench/orthogonal_bench/chipseq_k562
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

# Pinned released GRCh38 ENCODE K562 TF ChIP-seq experiments (0 ERROR audits).
PINNED_K562_CHIPSEQ: dict[str, str] = {
    "CREB1": "ENCSR000BSO",
    "CTCF": "ENCSR000EGM",
    "ELF1": "ENCSR744CXJ",
    "GABPA": "ENCSR290MUH",
    "GATA1": "ENCSR000EFT",
    "JUN": "ENCSR946WBN",
    "NFYA": "ENCSR163VTS",
    "NRF1": "ENCSR494TDU",
    "SP1": "ENCSR991ELG",
    "TBP": "ENCSR000EHA",
    "YY1": "ENCSR000BMH",
    "ZNF143": "ENCSR427WZJ",
}

ENCODE_BASE = "https://www.encodeproject.org"


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _pick_encode_files(exp_json: dict) -> tuple[dict | None, dict | None]:
    """Select preferred GRCh38 IDR narrowPeak BED and fold-change-over-control BigWig."""
    files = [
        f
        for f in exp_json.get("files", [])
        if f.get("assembly") == "GRCh38" and f.get("status") == "released"
    ]
    preferred_default = [f for f in files if f.get("preferred_default")]

    def _pick(cands: list[dict], *, fmt: str, out_types: tuple[str, ...]) -> dict | None:
        for ot in out_types:
            for pool in (preferred_default, files):
                hits = [
                    f for f in pool if f.get("file_format") == fmt and f.get("output_type") == ot
                ]
                if hits:
                    # Prefer merged-replicate files (most biological_replicates)
                    hits.sort(
                        key=lambda x: (
                            len(x.get("biological_replicates", [])),
                            x.get("accession", ""),
                        ),
                        reverse=True,
                    )
                    return hits[0]
        return None

    bed = _pick(
        files,
        fmt="bed",
        out_types=(
            "IDR thresholded peaks",
            "conservative IDR thresholded peaks",
            "optimal IDR thresholded peaks",
            "pseudoreplicated peaks",
        ),
    )
    bw = _pick(
        files,
        fmt="bigWig",
        out_types=("fold change over control", "signal p-value"),
    )
    return bed, bw


def _download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for peaks, signal BigWigs, and manifest.tsv.",
    )
    parser.add_argument(
        "--tfs",
        nargs="+",
        default=sorted(PINNED_K562_CHIPSEQ.keys()),
        choices=sorted(PINNED_K562_CHIPSEQ.keys()),
        help="Subset of TFs to download (default: all 12).",
    )
    parser.add_argument(
        "--peaks-only",
        action="store_true",
        help="Download only IDR narrowPeak BED files (skip ~200–500 MB fold-change BigWigs).",
    )
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = [
        "tf\texperiment_id\tpeaks_encff\tpeaks_output_type\tpeaks_path\t"
        "signal_encff\tsignal_output_type\tsignal_path"
    ]

    for tf in args.tfs:
        exp_id = PINNED_K562_CHIPSEQ[tf]
        print(f"[{tf}] Querying {exp_id} ...", flush=True)
        exp_json = _fetch_json(f"{ENCODE_BASE}/experiments/{exp_id}/?format=json")
        bed, bw = _pick_encode_files(exp_json)
        if bed is None:
            raise RuntimeError(f"No released GRCh38 IDR peaks found for {tf} ({exp_id})")

        bed_acc = bed["accession"]
        bed_path = out_dir / f"{tf}_{exp_id}_{bed_acc}.bed.gz"
        print(f"  peaks:  {bed_acc} ({bed['output_type']}) -> {bed_path.name}", flush=True)
        _download(f"{ENCODE_BASE}{bed['href']}", bed_path)

        bw_acc = bw["accession"] if bw is not None else ""
        bw_ot = bw["output_type"] if bw is not None else ""
        bw_path_str = ""
        if bw is not None and not args.peaks_only:
            bw_path = out_dir / f"{tf}_{exp_id}_{bw_acc}.bigWig"
            print(f"  signal: {bw_acc} ({bw_ot}) -> {bw_path.name}", flush=True)
            _download(f"{ENCODE_BASE}{bw['href']}", bw_path)
            bw_path_str = str(bw_path)

        manifest_rows.append(
            f"{tf}\t{exp_id}\t{bed_acc}\t{bed['output_type']}\t{bed_path}\t"
            f"{bw_acc}\t{bw_ot}\t{bw_path_str}"
        )

    manifest_path = out_dir / "manifest.tsv"
    manifest_path.write_text("\n".join(manifest_rows) + "\n")
    print(f"Wrote manifest to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

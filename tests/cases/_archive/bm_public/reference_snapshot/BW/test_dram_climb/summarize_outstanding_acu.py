#!/usr/bin/env python3
"""Join outstanding sweep results with selected fields from full ACU raw CSVs.

The per-case ``acu_raw.csv`` files remain the source of truth and are never
modified.  This script only creates a compact cross-case table for locating
the throughput/throttle knee.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys


KEY_METRICS = [
    "Kernel Name",
    "ppu__time_duration.sum",
    "cu__cycles_active.avg",
    "cu__cycles_elapsed.avg",
    "cu__memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "cu__pu_pipe_lsu_request_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "kvd__requests_load_pipe_lsu.sum",
    "kvd__transactions_load_pipe_lsu.avg",
    "kvd__transactions_load_pipe_lsu.sum.pct_of_peak_sustained_elapsed",
    "l2__transactions_load_pipe_l1.avg",
    "l2__transactions_load_pipe_l1.avg.pct_of_peak_sustained_elapsed",
    "llc__transactions_load_pipe_fabric.avg",
    "llc__transactions_load_pipe_fabric.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes_read.sum",
    "dram__bytes_read.sum.per_second",
    "dram__bytes_read.sum.pct_of_peak_sustained_elapsed",
    "dram__sectors_read.sum",
    "ppu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "pu__we_average_warps_issue_stalled_memory_dependency_per_issue_active.ratio",
    "pu__we_average_warps_issue_stalled_memory_throttle_per_issue_active.ratio",
    "pu__we_average_warps_issue_stalled_memory_pipe_busy_per_issue_active.ratio",
    "launch__registers_per_thread",
    "launch__occupancy_warps_per_cu",
    "launch__occupancy_of_cu",
    "launch__waves_per_cu",
]

DERIVED_FIELDS = [
    "candidate_warp_loads_per_block",
    "candidate_warp_loads_per_sm",
    "candidate_requested_bytes_per_sm_batch",
]


def positive_int(row: dict[str, str], field: str) -> int | None:
    try:
        value = int(row.get(field, ""))
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def add_candidate_loads(row: dict[str, str]) -> None:
    """Add launch-level candidates; these are not hardware queue readings."""
    ilp = positive_int(row, "ilp")
    warps = positive_int(row, "warps_per_block")
    blocks_per_sm = positive_int(row, "blocks_per_sm")
    if ilp is None or warps is None or blocks_per_sm is None:
        for field in DERIVED_FIELDS:
            row[field] = ""
        return

    per_block = ilp * warps
    per_sm = per_block * blocks_per_sm
    row["candidate_warp_loads_per_block"] = str(per_block)
    row["candidate_warp_loads_per_sm"] = str(per_sm)
    # Each coalesced scalar warp-load instruction requests 32 lanes * 4 bytes.
    row["candidate_requested_bytes_per_sm_batch"] = str(per_sm * 128)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        help="default: RUN_DIR/acu_key_metrics.csv",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    summary_path = run_dir / "summary.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)

    output = args.output or (run_dir / "acu_key_metrics.csv")
    summary_rows = read_csv(summary_path)
    base_fields = list(summary_rows[0].keys()) if summary_rows else []
    output_fields = (
        base_fields + DERIVED_FIELDS + ["profile_row", "raw_csv"] + KEY_METRICS
    )

    joined: list[dict[str, str]] = []
    missing: list[str] = []
    for base in summary_rows:
        case_dir_text = base.get("case_dir", "")
        if not case_dir_text:
            continue
        case_dir = Path(case_dir_text)
        raw_path = case_dir / "acu_raw.csv"
        if not raw_path.is_file():
            missing.append(str(raw_path))
            continue

        raw_rows = read_csv(raw_path)
        for index, raw in enumerate(raw_rows):
            row = dict(base)
            add_candidate_loads(row)
            row["profile_row"] = str(index)
            row["raw_csv"] = str(raw_path)
            for metric in KEY_METRICS:
                row[metric] = raw.get(metric, "")
            joined.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(joined)

    print(f"summary rows : {len(summary_rows)}")
    print(f"joined rows  : {len(joined)}")
    print(f"missing raw  : {len(missing)}")
    print(f"output       : {output}")
    if missing:
        missing_path = run_dir / "missing_acu_raw.txt"
        missing_path.write_text("\n".join(missing) + "\n", encoding="utf-8")
        print(f"missing list : {missing_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

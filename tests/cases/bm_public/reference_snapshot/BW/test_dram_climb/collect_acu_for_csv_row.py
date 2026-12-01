#!/usr/bin/env python3
"""Run a full ACU profile for one data row in the memory-bandwidth CSV.

`--row` is one-based and excludes the CSV header. For example, `--row 3`
selects the third data record (physical CSV line 4).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


REQUIRED_COLUMNS = {
    "requested_x_y_mib",
    "load_policy",
    "ilp",
    "threads_per_block",
    "blocks_per_sm",
    "kernel_repeat",
    "bytes_per_array",
}

# With profiler_trials=1, every thread configuration launches one warm-up
# kernel followed by one timed kernel. launch-skip is zero-based among kernels
# matching SimtHbmReadBw.
TIMED_LAUNCH_SKIP = {
    128: 1,
    256: 3,
    512: 5,
    1024: 7,
}


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def read_data_row(csv_path: Path, row_number: int) -> tuple[dict[str, str], list[str]]:
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")

        missing = REQUIRED_COLUMNS.difference(reader.fieldnames)
        if missing:
            raise ValueError(
                "CSV is missing required columns: " + ", ".join(sorted(missing))
            )

        for current_row, record in enumerate(reader, start=1):
            if current_row == row_number:
                return record, reader.fieldnames

    raise IndexError(f"CSV contains fewer than {row_number} data rows")


def policy_to_flag(policy: str) -> tuple[int, str]:
    normalized = policy.strip().lower()
    if normalized in {"ld.global.ca", "ca", "1"}:
        return 1, "ca"
    if normalized in {"ld.global.cg", "cg", "0"}:
        return 0, "cg"
    raise ValueError(f"unsupported load_policy: {policy!r}")


def shell_join(parts: list[str]) -> str:
    if hasattr(shlex, "join"):
        return shlex.join(parts)
    return " ".join(shlex.quote(item) for item in parts)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect a full ACU report for one row of the bandwidth CSV."
    )
    parser.add_argument("csv", type=Path, help="Input full-sweep CSV")
    parser.add_argument(
        "--row",
        required=True,
        type=positive_int,
        help="1-based data-row number; the header is not counted",
    )
    parser.add_argument(
        "--benchmark",
        default="./memory_read_bandwidth_benchmark",
        help="Benchmark executable (default: ./memory_read_bandwidth_benchmark)",
    )
    parser.add_argument(
        "--acu",
        default="acu",
        help="ACU executable (default: acu)",
    )
    parser.add_argument(
        "--gpu",
        help=(
            "CUDA_VISIBLE_DEVICES value; if omitted, inherit the current "
            "environment without forcing a card"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("acu_by_csv_row"),
        help="Result root directory (default: acu_by_csv_row)",
    )
    parser.add_argument(
        "--cache-control",
        choices=("none", "all"),
        default="none",
        help="ACU cache-control mode (default: none)",
    )
    parser.add_argument(
        "--profiler-trials",
        type=positive_int,
        default=1,
        help="Trials used only for the ACU rerun (default: 1)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print and save the command without running ACU",
    )
    args = parser.parse_args()

    csv_path = args.csv.resolve()
    record, fieldnames = read_data_row(csv_path, args.row)

    requested_mib = int(record["requested_x_y_mib"])
    ilp = int(record["ilp"])
    threads = int(record["threads_per_block"])
    blocks_per_sm = int(record["blocks_per_sm"])
    kernel_repeat = int(record["kernel_repeat"])
    bytes_per_array = int(record["bytes_per_array"])
    use_ld_ca, policy_short = policy_to_flag(record["load_policy"])

    if threads not in TIMED_LAUNCH_SKIP:
        raise ValueError(
            f"unsupported threads_per_block={threads}; expected one of "
            f"{sorted(TIMED_LAUNCH_SKIP)}"
        )

    # Generalized skip for profiler_trials >= 1:
    # each preceding thread configuration contributes one warm-up plus N trials.
    thread_order = [128, 256, 512, 1024]
    position = thread_order.index(threads)
    launch_skip = position * (1 + args.profiler_trials) + 1

    actual_x_y_mib = 2.0 * bytes_per_array / (1024.0 * 1024.0)
    case_name = (
        f"row{args.row:04d}_ws{requested_mib}_actual{actual_x_y_mib:.3f}mib_"
        f"{policy_short}_ilp{ilp}_bpsm{blocks_per_sm}_t{threads}"
    )
    case_dir = (args.output_root / case_name).resolve()
    case_dir.mkdir(parents=True, exist_ok=True)

    raw_csv = case_dir / "acu_raw.csv"
    report_path = case_dir / "acu_full"
    stdout_path = case_dir / "stdout.log"
    stderr_path = case_dir / "stderr.log"

    command = [
        args.acu,
        "--set=full",
        "--target-processes",
        "all",
        "--kernel-name-base",
        "function",
        "--kernel-name",
        "regex:^SimtHbmReadBw",
        "--launch-skip",
        str(launch_skip),
        "--launch-count",
        "1",
        "--kill",
        "yes",
        "--cache-control",
        args.cache_control,
        "--page",
        "raw",
        "--csv-file",
        str(raw_csv),
        "-o",
        str(report_path),
        "-f",
        args.benchmark,
        str(requested_mib),
        str(kernel_repeat),
        str(args.profiler_trials),
        str(blocks_per_sm),
        str(use_ld_ca),
        str(ilp),
    ]

    metadata = {
        "source_csv": str(csv_path),
        "data_row": args.row,
        "physical_csv_line": args.row + 1,
        "selected_row": {name: record.get(name, "") for name in fieldnames},
        "requested_x_y_mib": requested_mib,
        "actual_x_y_mib": actual_x_y_mib,
        "threads_per_block": threads,
        "profiler_trials": args.profiler_trials,
        "launch_skip": launch_skip,
        "cuda_visible_devices": (
            str(args.gpu)
            if args.gpu is not None
            else os.environ.get("CUDA_VISIBLE_DEVICES", "<inherited/unset>")
        ),
        "command": command,
    }
    (case_dir / "selected_row.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    display_command = shell_join(command)
    if args.gpu is not None:
        display_command = (
            f"CUDA_VISIBLE_DEVICES={shlex.quote(str(args.gpu))} " + display_command
        )
    (case_dir / "command.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n" + display_command + "\n",
        encoding="utf-8",
    )

    print(f"Selected data row : {args.row} (physical CSV line {args.row + 1})")
    print(f"Requested x+y     : {requested_mib} MiB")
    print(f"Actual x+y        : {actual_x_y_mib:.6f} MiB")
    print(f"Policy / ILP      : {record['load_policy']} / {ilp}")
    print(f"Threads / blocks  : {threads} / {record.get('blocks', '?')}")
    print(f"Blocks per SM     : {blocks_per_sm}")
    print(f"Kernel repeat     : {kernel_repeat}")
    print(f"Launch skip       : {launch_skip}")
    print(f"Result directory  : {case_dir}")
    print("Command:")
    print(display_command)

    if args.dry_run:
        print("Dry run: ACU was not started.")
        return 0

    env = os.environ.copy()
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr_handle:
        completed = subprocess.run(
            command,
            env=env,
            stdout=stdout_handle,
            stderr=stderr_handle,
            check=False,
        )

    print(f"ACU exit code      : {completed.returncode}")
    print(f"stdout             : {stdout_path}")
    print(f"stderr             : {stderr_path}")
    if completed.returncode != 0:
        print("ACU failed; inspect stderr.log and stdout.log.", file=sys.stderr)
    return completed.returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, IndexError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

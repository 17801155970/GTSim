#!/usr/bin/env python3
import argparse
import csv
import re
import statistics
import subprocess
from pathlib import Path


CONFIG_RE = re.compile(
    r"mode=(?P<mode>\w+).*?blocks=(?P<blocks>\d+)(?:\(auto\))?.*?"
    r"threads=(?P<threads>\d+).*?device_cus=(?P<device_cus>\d+).*?"
    r"resident_blocks_per_cu=(?P<blocks_per_cu>\d+)"
)
BW_RE = re.compile(
    r"kernel_time=(?P<ms>[0-9.]+)\s*ms,\s*"
    r"requested_user_BW=(?P<gbps>[0-9.]+)\s*GB/s"
)
PATTERN_CONFIG_RE = re.compile(
    r"array_gib=(?P<array_gib>[0-9.]+).*?burst_tx=(?P<burst_tx>\d+).*?"
    r"burst_bytes=(?P<burst_bytes>\d+).*?stride_tx=(?P<stride_tx>\d+).*?"
    r"stride_bytes=(?P<stride_bytes>\d+).*?coverage_pct=(?P<coverage_pct>[0-9.]+).*?"
    r"blocks=(?P<blocks>\d+)(?:\(auto\))?.*?threads=(?P<threads>\d+).*?"
    r"device_cus=(?P<device_cus>\d+).*?resident_blocks_per_cu=(?P<blocks_per_cu>\d+)"
)
PATTERN_BW_RE = re.compile(
    r"kernel_time=(?P<ms>[0-9.]+)\s*ms,\s*"
    r"requested_read_BW=(?P<gbps>[0-9.]+)\s*GB/s"
)


def run_command(args, command_log):
    proc = subprocess.run(args, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT)
    command_log.write("$ " + " ".join(str(x) for x in args) + "\n")
    command_log.write(proc.stdout)
    command_log.write("\n")
    command_log.flush()
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(args)}")
    return proc.stdout


def parse_core_output(text):
    config = CONFIG_RE.search(text)
    bw = BW_RE.search(text)
    if not config or not bw:
        raise ValueError(f"cannot parse dram_bw output:\n{text}")
    row = {k: int(v) if k != "mode" else v
           for k, v in config.groupdict().items()}
    row["kernel_time_ms"] = float(bw.group("ms"))
    row["requested_user_GBps"] = float(bw.group("gbps"))
    return row


def parse_pattern_output(text):
    config = PATTERN_CONFIG_RE.search(text)
    bw = PATTERN_BW_RE.search(text)
    if not config or not bw:
        raise ValueError(f"cannot parse burst/stride output:\n{text}")
    row = {}
    for key, value in config.groupdict().items():
        row[key] = float(value) if key in {"array_gib", "coverage_pct"} else int(value)
    row["kernel_time_ms"] = float(bw.group("ms"))
    row["requested_read_GBps"] = float(bw.group("gbps"))
    return row


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, group_keys, value_key):
    grouped = {}
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        grouped.setdefault(key, []).append(row)

    result = []
    for key, group in grouped.items():
        values = [row[value_key] for row in group]
        item = {name: value for name, value in zip(group_keys, key)}
        for name in group[0]:
            if name not in item and name not in {"repeat", value_key, "kernel_time_ms"}:
                item[name] = group[0][name]
        item["repeats"] = len(values)
        item[f"{value_key}_median"] = statistics.median(values)
        item[f"{value_key}_min"] = min(values)
        item[f"{value_key}_max"] = max(values)
        result.append(item)
    return result


def core_points(cu_count):
    preferred = [1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 36]
    return [x for x in preferred if x < cu_count] + [cu_count]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dram-exe", default="./dram_bw")
    parser.add_argument("--pattern-exe", default="./dram_burst_stride")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--gib", type=float, default=8.0)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--preheat-iters", type=int, default=20)
    parser.add_argument("--pattern-warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=512)
    parser.add_argument("--modes", default="read,write,copy")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    core_raw = []
    pattern_raw = []

    with (outdir / "commands.log").open("w", encoding="utf-8") as command_log:
        for mode in [x.strip() for x in args.modes.split(",") if x.strip()]:
            preheat = run_command([
                args.dram_exe, str(args.gib), "5", mode, "0",
                str(args.threads), str(args.preheat_iters),
            ], command_log)
            launch = parse_core_output(preheat)
            cu_count = launch["device_cus"]
            blocks_per_cu = launch["blocks_per_cu"]

            for equivalent_cus in core_points(cu_count):
                blocks = equivalent_cus * blocks_per_cu
                for repeat in range(1, args.repeats + 1):
                    output = run_command([
                        args.dram_exe, str(args.gib), str(args.iters), mode,
                        str(blocks), str(args.threads), str(args.warmup),
                    ], command_log)
                    row = parse_core_output(output)
                    row["equivalent_cus"] = equivalent_cus
                    row["repeat"] = repeat
                    core_raw.append(row)

        # Reheat with the proven contiguous read kernel before pattern tests.
        run_command([
            args.dram_exe, str(args.gib), "5", "read", "0",
            str(args.threads), str(args.preheat_iters),
        ], command_log)

        for burst in [1, 2, 4, 8, 16]:
            for stride_multiplier in [1, 2, 4, 8]:
                stride_tx = burst * stride_multiplier
                for repeat in range(1, args.repeats + 1):
                    output = run_command([
                        args.pattern_exe, str(args.gib), str(args.iters),
                        str(burst), str(stride_tx), "0", str(args.threads),
                        str(args.pattern_warmup),
                    ], command_log)
                    row = parse_pattern_output(output)
                    row["stride_multiplier"] = stride_multiplier
                    row["repeat"] = repeat
                    pattern_raw.append(row)

    core_columns = [
        "mode", "equivalent_cus", "blocks", "threads", "device_cus",
        "blocks_per_cu", "repeat", "kernel_time_ms", "requested_user_GBps",
    ]
    write_csv(outdir / "core_ramp_raw.csv", core_raw, core_columns)
    core_summary = summarize(core_raw, ["mode", "equivalent_cus"],
                             "requested_user_GBps")
    core_summary_columns = [
        "mode", "equivalent_cus", "blocks", "threads", "device_cus",
        "blocks_per_cu", "repeats", "requested_user_GBps_median",
        "requested_user_GBps_min", "requested_user_GBps_max",
    ]
    write_csv(outdir / "core_ramp_summary.csv", core_summary,
              core_summary_columns)

    pattern_columns = [
        "array_gib", "burst_tx", "burst_bytes", "stride_tx", "stride_bytes",
        "stride_multiplier", "coverage_pct", "blocks", "threads",
        "device_cus", "blocks_per_cu", "repeat", "kernel_time_ms",
        "requested_read_GBps",
    ]
    write_csv(outdir / "burst_stride_raw.csv", pattern_raw, pattern_columns)
    pattern_summary = summarize(
        pattern_raw, ["burst_tx", "stride_tx"], "requested_read_GBps")
    pattern_summary_columns = [
        "array_gib", "burst_tx", "stride_tx", "burst_bytes", "stride_bytes",
        "stride_multiplier", "coverage_pct", "blocks", "threads",
        "device_cus", "blocks_per_cu", "repeats",
        "requested_read_GBps_median", "requested_read_GBps_min",
        "requested_read_GBps_max",
    ]
    write_csv(outdir / "burst_stride_summary.csv", pattern_summary,
              pattern_summary_columns)

    print(f"core cases: {len(core_raw)}")
    print(f"burst/stride cases: {len(pattern_raw)}")
    print(f"results: {outdir}")


if __name__ == "__main__":
    main()

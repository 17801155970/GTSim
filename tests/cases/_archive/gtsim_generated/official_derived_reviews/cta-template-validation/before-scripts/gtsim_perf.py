"""Optional host measurements. Worker sums and process peaks are not wall totals."""
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter, process_time

from gtsim_cache import digest_file


def peak_rss():
    try:
        import resource
        size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return size if sys.platform == "darwin" else size * 1024
    except ImportError:
        return None


def host_info(jobs, temporary_directory):
    quota = Path("/sys/fs/cgroup/cpu.max")
    return dict(python=sys.version, platform=platform.platform(), jobs=jobs, cpu_count=os.cpu_count(),
                affinity_cpus=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                visible_cgroup_cpu_max=quota.read_text().strip() if quota.is_file() else None,
                temporary_directory=str(Path(temporary_directory).resolve()),
                peak_rss_source="getrusage_process_lifetime" if sys.platform != "win32" else "unavailable",
                timing_note="worker sums overlap; result wait includes worker execution and IPC; process peaks are not simultaneous")


def measured_build(build, ir, spec, enabled):
    if not enabled:
        return (*build(ir, *spec), None)
    wall, cpu = perf_counter(), process_time()
    nodes, peak = build(ir, *spec)
    return nodes, peak, dict(block=spec[2], worker_pid=os.getpid(), wall_seconds=perf_counter()-wall,
                             cpu_seconds=process_time()-cpu, peak_rss_bytes=peak_rss())


def collect_build(stats, sample):
    if stats is None or sample is None:
        return
    stats.setdefault("ctas", []).append(sample)
    stats["worker_cpu_seconds_sum"] = stats.get("worker_cpu_seconds_sum", 0) + sample["cpu_seconds"]
    stats["cta_build_seconds_sum"] = stats.get("cta_build_seconds_sum", 0) + sample["wall_seconds"]
    peaks = stats.setdefault("worker_peak_rss_bytes", {})
    pid = str(sample["worker_pid"])
    peaks[pid] = max(peaks.get(pid) or 0, sample["peak_rss_bytes"] or 0) or None


def run_native(dag, args, manifest, record_simulation):
    """Shared execution path for freshly built and independently replayed DAGs."""
    binary = args.sim or shutil.which("gtsim_ir", path=str(Path(__file__).resolve().parent)) or "gtsim_ir"
    resolved = Path(shutil.which(binary) or binary).resolve()
    manifest["simulator"] = dict(executable=str(resolved), sha256=digest_file(resolved))
    env = os.environ.copy()
    if args.config_dir:
        env["GTSIM_CONFIG_DIR"] = str(args.config_dir.resolve())
    manifest["config_dir_override"] = env.get("GTSIM_CONFIG_DIR")
    command = [str(resolved)]
    for flag, value in (("--timeline", args.timeline), ("--timeline-blocks", args.timeline_blocks),
                        ("--residency", args.residency), ("--fabric-trace", args.fabric_trace)):
        if value:
            command.extend((flag, str(value)))
    manifest["timeline_blocks"] = args.timeline_blocks
    with tempfile.TemporaryDirectory(prefix="gtsim-run-", dir=args.temp_dir) as folder:
        performance = Path(folder) / "native.json"
        if args.stats:
            command += ["--perf-report", str(performance)]
        manifest["command"] = command
        started = perf_counter()
        with Path(dag).open("rb") as stream:
            result = subprocess.run(command, stdin=stream, text=True, capture_output=True, env=env)
        manifest.setdefault("wall_seconds", {})["native_process"] = perf_counter() - started
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        record_simulation(manifest, result.stdout)
        if args.stats and performance.is_file():
            manifest.setdefault("performance", {})["native"] = json.loads(performance.read_bytes())
        if result.stderr:
            manifest["diagnostic"] = result.stderr
        manifest.update(status="passed" if result.returncode == 0 else "failed", returncode=result.returncode)
        return result.returncode

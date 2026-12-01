"""Refresh all archived scenarios with the current local PPU model."""
import ast
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
REPO = WORK / "GTSim-ppu"
OLD = WORK / "deepseek-v41-pipelines"
SIM = WORK / "bm-gtsim-review-20261127/kvd-effective-validation/build/gtsim_ir"
FIXTURES = WORK / "gtsim-v41-sZTveo/fixtures"
DATA = ROOT / "replay"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    DATA.mkdir(exist_ok=True)
    (ROOT / "tmp").mkdir(exist_ok=True)
    cases = next(ast.literal_eval(node.value) for node in ast.parse((OLD / "render.py").read_text()).body
                 if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CASES" for t in node.targets))
    cases.update({
        "aiu_on": ("BF16 matmul · AIU 开启", "(M,N,K) = (128,64,96)", "2 个 CTA、每 CTA 4 个 warp；采用 AIU 异步加载到 TSM，保留 commit/wait 与数据依赖。"),
        "aiu_off": ("BF16 matmul · AIU 关闭", "(M,N,K) = (128,64,96)", "与 AIU 开启版相同矩阵尺寸；使用普通 vector load → register → TSM store，再加载矩阵片段。"),
    })
    # The previous report sampled two expert CTAs. This refresh records all 18.
    family, shape, _ = cases["gemm_fp4_expert"]
    cases["gemm_fp4_expert"] = (family, shape, "K=5120、N=2304 取模型宽度，M=32 为测试设定。完整模拟并记录全部 18 个 CTA。")
    config = REPO / "configs/ppu15/device.cfg"
    settings = dict(line.split("=",1) for line in config.read_text().splitlines() if line and not line.startswith("#"))
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=REPO)
    with gzip.GzipFile(filename=str(ROOT / "workspace.patch.gz"), mode="wb", mtime=0) as f:
        f.write(patch)
    snapshot = {
        "generated_at": datetime.now(ZoneInfo("Asia/Hong_Kong")).isoformat(timespec="seconds"),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO,text=True).strip(),
        "dirty_workspace": True,
        "patch_sha256": digest(ROOT / "workspace.patch.gz"),
        "simulator_sha256": digest(SIM), "profile_sha256": digest(config),
        "profile": config.read_text(), "settings": settings,
        "model_config": json.loads((OLD / "inference-config.json").read_text()),
        "cases": {key: dict(family=value[0],shape=value[1],note=value[2]) for key,value in cases.items()},
        "source_files": {str(p.relative_to(REPO)): digest(p) for folder in ("include","src","scripts","workloads","configs")
                         for p in (REPO / folder).rglob("*") if p.is_file() and "__pycache__" not in str(p)},
        "fixture_provenance": "DeepSeek reference revision 1bae0e10; tilelang-for-sail cd65f13d; target ppu_15. Existing device IR, freshly imported and simulated; no SDK recompilation.",
    }
    (ROOT / "snapshot.json").write_text(json.dumps(snapshot, ensure_ascii=False,indent=2))
    env = {**os.environ, "GTSIM_CONFIG_DIR": str(REPO / "configs"), "TMPDIR": str(ROOT / "tmp"), "PYTHONDONTWRITEBYTECODE":"1"}

    def replay(name):
        prior=DATA/(name+".run.json")
        if "--resume" in sys.argv and prior.exists():
            previous=json.loads(prior.read_text())
            if (previous.get("status")=="passed" and previous.get("profile",{}).get("sha256")==snapshot["profile_sha256"]
                and previous.get("simulator",{}).get("sha256")==snapshot["simulator_sha256"]
                and all((DATA/(name+suffix)).exists() for suffix in (".tsv.gz",".residency.tsv.gz",".log.gz"))):
                print("REUSE VALIDATED",name,flush=True)
                return
        start = time.monotonic()
        fixture = REPO / "tests/data/tilelang" / (name+".json.gz") if name.startswith("aiu_") else FIXTURES / (name+".json.gz")
        shutil.copyfile(fixture, DATA / (name+".tir.json.gz"))
        command = ["python3", str(REPO / "scripts/gtsim_tilelang.py"), str(fixture), "--sim", str(SIM),
                   "--jobs", "4" if name=="gemm_fp4_expert" else "1", "--timeline", str(DATA/(name+".tsv")),
                   "--residency", str(DATA/(name+".residency.tsv")), "--report", str(DATA/(name+".run.json"))]
        inputs = OLD / "replay" / (name+".inputs.json")
        if inputs.exists():
            shutil.copyfile(inputs, DATA/inputs.name)
            command.extend(("--inputs", str(DATA/inputs.name)))
        print("START", name, flush=True)
        with (DATA / (name+".log")).open("w") as log:
            result = subprocess.run(command, env=env, stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(name + ": " + (DATA/(name+".log")).read_text()[-3000:])
        report = json.loads((DATA/(name+".run.json")).read_text())
        assert report["status"] == "passed" and report["profile"]["sha256"] == snapshot["profile_sha256"]
        assert report["simulator"]["sha256"] == snapshot["simulator_sha256"]
        assert report["timeline_blocks"] is None and report["register_policy"] == "auto"
        total = sum(report["nodes"].values())
        count=0; end=0; blocks=set()
        with (DATA/(name+".tsv")).open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                assert int(row["id"]) == count
                assert 0 <= int(row["issue"]) <= int(row["end"])
                blocks.add(int(row["block"]))
                end=max(end,int(row["end"]))
                count+=1
        assert count == total and end == report["completion_cycle"]
        assert len(blocks) == __import__("math").prod(report["grid"])
        # Lossless embedded attachments are small even for the complete expert trace.
        for suffix in (".tsv", ".residency.tsv", ".log"):
            src=DATA/(name+suffix)
            with src.open("rb") as raw, gzip.GzipFile(filename=str(src)+".gz", mode="wb",compresslevel=6,mtime=0) as compressed:
                shutil.copyfileobj(raw,compressed)
        print("DONE",name,"cycles",end,"nodes",count,"seconds",round(time.monotonic()-start,1),flush=True)

    # Keep the million-node expert case alone to fit an 8 GiB local WSL VM.
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(replay,[name for name in cases if name != "gemm_fp4_expert"]))
    replay("gemm_fp4_expert")
    assert digest(SIM)==snapshot["simulator_sha256"] and digest(config)==snapshot["profile_sha256"]
    print("ALL 15 SCENARIOS VALIDATED",flush=True)


if __name__ == "__main__":
    main()

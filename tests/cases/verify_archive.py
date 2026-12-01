"""Verify source bytes, bundled copies and self-contained case references."""
import ast
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path, compressed=False):
    sha = hashlib.sha256()
    size = 0
    with (gzip.open(path, "rb") if compressed else path.open("rb")) as stream:
        for data in iter(lambda: stream.read(2**20), b""):
            sha.update(data)
            size += len(data)
    return size, sha.hexdigest()


def case_path(folder, relative):
    path = (folder / relative).resolve()
    assert folder.resolve() in path.parents and path.exists(), (folder, relative)
    return path


def main():
    files = read(ROOT / "files.json")
    for row in files:
        assert digest(ROOT / row["path"], row["gzip_wrapped"]) == (row["bytes"], row["sha256"]), row["path"]
    copies = read(ROOT / "bundled_files.json")
    for row in copies:
        expected = (row["bytes"], row["sha256"])
        assert digest(ROOT / row["path"]) == expected, row["path"]
        assert digest(ROOT / row["archive"], row["unpack_gzip"]) == expected, row["archive"]
    count = 0
    for row in read(ROOT / "index.json")["cases"]:
        if "manifest" not in row:
            for key in ("dag", "evidence"):
                if row.get(key):
                    assert (ROOT / row[key]).is_file(), row[key]
            continue
        manifest = ROOT / row["manifest"]
        folder = manifest.parent
        case = read(manifest)
        assert case["schema"] == 2 and case["path_base"] == "case_directory"
        assert (folder / "README.md").is_file() and (folder / "run.py").is_file()
        for source in case["sources"]:
            path = case_path(folder, source)
            ast.parse(path.read_text(encoding="utf-8-sig"))
        for source in case.get("supplemental_sources", []):
            assert digest(case_path(folder, source["path"]))[1] == source["sha256"]
        for kernel in case["kernels"]:
            tir = case_path(folder, kernel["tir"])
            report = read(case_path(folder, kernel["report"]))
            read(case_path(folder, kernel["inputs_file"]))
            assert digest(tir, tir.suffix == ".gz")[1] == report["tir_sha256"], (case["id"], kernel["name"])
            if kernel.get("profile_root"):
                assert (case_path(folder, kernel["profile_root"]) / "ppu15/device.cfg").is_file()
            for value in kernel["artifacts"].values():
                case_path(folder, value)
        count += 1
    print(f"Verified {len(files)} archive records, {len(copies)} bundled copies and {count} self-contained case manifests.")


if __name__ == "__main__":
    main()

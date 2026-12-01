"""Content-addressed, immutable DAG artifacts; no simulated cache state is saved."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

SCHEMA = 1
DSL_VERSIONS = (5, 6, 7, 8)
BUILD_MODULES = ("gtsim_tilelang.py", "gtsim_ranges.py", "gtsim_scalar.py", "gtsim_cache.py", "gtsim_perf.py", "gtsim_templates.py")


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identity_key(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def module_versions(folder):
    return {name: digest_file(folder / name) for name in BUILD_MODULES}


def sidecar(dag):
    return Path(str(dag) + ".manifest.json")


def distinct_paths(paths):
    for index, path in enumerate(paths):
        for other in paths[:index]:
            if path.resolve() == other.resolve():
                return False
            if path.exists() and other.exists() and path.samefile(other):
                return False
    return True


def validate_artifact(dag, identity=None):
    """Reject partial/corrupt artifacts; native parsing still validates the DSL."""
    dag = Path(dag)
    try:
        manifest = json.loads(sidecar(dag).read_bytes())
        if (manifest["schema"] != SCHEMA or manifest["status"] != "built"
                or manifest["key"] != identity_key(manifest["identity"])
                or manifest["identity"]["dsl_version"] not in DSL_VERSIONS
                or manifest["metadata_sha256"] != identity_key({name: manifest[name] for name in ("identity", "dag", "build")})
                or (identity is not None and manifest["key"] != identity_key(identity))
                or dag.stat().st_size != manifest["dag"]["bytes"]
                or digest_file(dag) != manifest["dag"]["sha256"]):
            raise ValueError("identity, format, size or hash mismatch")
        with dag.open("rb") as stream:
            version = manifest["identity"]["dsl_version"]
            if not stream.readline().startswith(f"GTSIM_PPU15_DAG_V{version} ".encode()):
                raise ValueError("DAG header does not match its manifest")
        return manifest
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid DAG artifact {dag}: {error}") from error


def cache_lookup(root, identity):
    entry = Path(root) / identity_key(identity)
    if not entry.exists():
        return None
    dag = entry / "workload.dag"
    return dag, validate_artifact(dag, identity)


def describe_artifact(dag, identity, build):
    manifest = dict(schema=SCHEMA, status="built", key=identity_key(identity), identity=identity,
                    dag=dict(sha256=digest_file(dag), bytes=Path(dag).stat().st_size), build=build)
    manifest["metadata_sha256"] = identity_key({name: manifest[name] for name in ("identity", "dag", "build")})
    return manifest


def publish_cache(root, dag, manifest):
    """Publish the complete directory atomically; concurrent builders use the winner."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / manifest["key"]
    staging = Path(tempfile.mkdtemp(prefix=".building-", dir=root))
    try:
        target = staging / "workload.dag"
        shutil.copyfile(dag, target)
        sidecar(target).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        try:
            os.rename(staging, destination)
        except OSError:
            if not destination.exists():
                raise
            winner = validate_artifact(destination / "workload.dag", manifest["identity"])
            if winner["dag"] != manifest["dag"]:
                raise ValueError("concurrent builds produced different DAGs for the same identity")
        return destination / "workload.dag"
    finally:
        if staging.exists():
            if staging.resolve().parent != root.resolve():
                raise ValueError("cache staging directory escaped its root")
            shutil.rmtree(staging)


def export_artifact(source, destination, manifest):
    """Commit metadata last. Interrupted exports fail subsequent hash validation."""
    destination = Path(destination)
    with tempfile.TemporaryDirectory(prefix=".dag-export-", dir=destination.parent) as folder:
        pending = Path(folder) / "workload.dag"
        shutil.copyfile(source, pending)
        metadata = sidecar(pending)
        metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(pending, destination)
        os.replace(metadata, sidecar(destination))

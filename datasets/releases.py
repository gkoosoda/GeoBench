from collections import Counter
import hashlib
import json
from pathlib import Path


def identity(path, raw):
    path = Path(path)
    digest = hashlib.sha256(raw).hexdigest()
    release = path.with_suffix(".manifest.json")
    if release.exists():
        info = json.loads(release.read_text(encoding="utf8"))
        if (
            info["sha256"] != digest
            or info["file"] != path.name
            or info["version"] != "0.2"
        ):
            raise ValueError("Release checksum or version mismatch")
        return {
            "file": path.name,
            "sha256": digest,
            "version": info["version"],
            "split": info["split"],
        }
    if path.name in ("geophysics_core_v0.2.jsonl", "geophysics_extended_v0.2.jsonl"):
        raise ValueError("Missing release manifest")
    return {"file": path.name, "sha256": digest, "version": "sha256:" + digest}


def verify_records(path, records):
    manifest = Path(path).with_suffix(".manifest.json")
    if not manifest.exists():
        return
    info = json.loads(manifest.read_text(encoding="utf8"))
    split = info["split"]
    if (
        split not in ("core", "extended")
        or info["file"] != f"geophysics_{split}_v0.2.jsonl"
    ):
        raise ValueError("Invalid split")
    if info["ids"] != [r["id"] for r in records] or info["count"] != len(records):
        raise ValueError("Release membership mismatch")
    for key in ("domain", "category", "subcategory", "difficulty", "competency_level"):
        if dict(Counter(r.get(key) for r in records)) != info.get(key):
            raise ValueError(f"Inconsistent manifest: {key}")
    for row in records:
        if row.get("dataset_version") != "0.2" or (
            split == "core" and row["domain"] != "CORE"
        ):
            raise ValueError("Invalid release member")

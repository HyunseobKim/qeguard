from __future__ import annotations

import hashlib
import json
import os
import shutil
import ssl
import tarfile
import urllib.request
from pathlib import Path


ROOT = Path(os.environ.get("QE_CASE_STUDY_ROOT", Path(__file__).resolve().parents[1]))
DOWNLOAD_DIR = ROOT / "_downloads"
PSEUDO_DIR = ROOT / "pseudos"
MANIFEST_PATH = ROOT / "study_manifest.json"
BASE_URL = "https://materialscloud-archive-failover.cineca.it/records/rcyfm-68h65/files"
METADATA_NAME = "SSSP_1.3.0_PBE_precision.json"
ARCHIVE_NAME = "SSSP_1.3.0_PBE_precision.tar.gz"


def _digest(path: Path, algorithm: str) -> str:
    hasher = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _download(name: str, expected_md5: str) -> Path:
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = DOWNLOAD_DIR / name
    if destination.exists() and _digest(destination, "md5") == expected_md5:
        return destination
    temporary = destination.with_suffix(destination.suffix + ".part")
    if temporary.exists():
        temporary.unlink()
    url = f"{BASE_URL}/{name}?download=1"
    print(f"downloading {url}")
    context = None
    if os.environ.get("QE_SSSP_INSECURE_TLS", "").strip().lower() in {"1", "true", "yes"}:
        print("WARNING: TLS certificate verification is disabled; published checksums remain enforced")
        context = ssl._create_unverified_context()
    with urllib.request.urlopen(url, timeout=180, context=context) as response, temporary.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    if _digest(temporary, "md5") != expected_md5:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"MD5 mismatch for {name}")
    temporary.replace(destination)
    return destination


def main() -> int:
    study = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    pseudo_spec = study["pseudopotentials"]
    metadata_path = _download(METADATA_NAME, pseudo_spec["metadata_md5"])
    archive_path = _download(ARCHIVE_NAME, pseudo_spec["archive_md5"])
    expected_sha256 = str(pseudo_spec.get("archive_sha256") or "").strip()
    if expected_sha256 and _digest(archive_path, "sha256") != expected_sha256:
        raise RuntimeError(f"SHA-256 mismatch for {ARCHIVE_NAME}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    elements = list(pseudo_spec["elements"])
    selected = {element: metadata[element] for element in elements}
    filenames = {item["filename"] for item in selected.values()}

    PSEUDO_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        members = [member for member in archive.getmembers() if Path(member.name).name in filenames]
        if {Path(member.name).name for member in members} != filenames:
            missing = sorted(filenames - {Path(member.name).name for member in members})
            raise RuntimeError(f"Missing pseudopotentials in SSSP archive: {missing}")
        for member in members:
            member.name = Path(member.name).name
            archive.extract(member, PSEUDO_DIR, filter="data")

    output = {
        "family": pseudo_spec["family"],
        "version": pseudo_spec["version"],
        "source_url": f"{BASE_URL}/{ARCHIVE_NAME}?download=1",
        "archive_md5": pseudo_spec["archive_md5"],
        "archive_sha256": _digest(archive_path, "sha256"),
        "elements": {},
    }
    for element, item in selected.items():
        path = PSEUDO_DIR / item["filename"]
        actual_md5 = _digest(path, "md5")
        if actual_md5 != item["md5"]:
            raise RuntimeError(f"Pseudopotential checksum mismatch for {element}")
        output["elements"][element] = {
            "filename": item["filename"],
            "md5": actual_md5,
            "sha256": _digest(path, "sha256"),
            "cutoff_wfc_Ry": float(item["cutoff_wfc"]),
            "cutoff_rho_Ry": float(item["cutoff_rho"]),
            "source_library": item.get("pseudopotential"),
        }
    manifest_out = PSEUDO_DIR / "selected_manifest.json"
    manifest_out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {manifest_out}")
    for element, item in output["elements"].items():
        print(
            f"{element}: {item['filename']} "
            f"ecutwfc={item['cutoff_wfc_Ry']} Ry ecutrho={item['cutoff_rho_Ry']} Ry"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

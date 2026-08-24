from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
SRC_DIR = PACKAGE_DIR.parent
RELEASE_ROOT = SRC_DIR.parent
DOCS_DIR = RELEASE_ROOT / "docs"
DATA_DIR = RELEASE_ROOT / "data"
BENCHMARK_DATA_DIR = DATA_DIR / "benchmark_data"
BENCHMARK_DIR = DATA_DIR / "benchmark"
ARTIFACTS_DIR = DATA_DIR / "artifacts" / "operational_validation"
QE_CASE_STUDY_ARTIFACTS_DIR = DATA_DIR / "artifacts" / "qe_case_studies"


def release_path(*parts: str) -> Path:
    return RELEASE_ROOT.joinpath(*parts)

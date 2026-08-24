#!/usr/bin/env python3
"""Verify which S1 comparator inputs are unchanged by descriptor rebuilding."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence


EXACT_FIELDS: Sequence[str] = (
    "id",
    "source",
    "formula",
    "match_group",
    "query",
    "label_type",
    "summary.structure.alat_bohr",
    "summary.structure.cell_vectors",
    "summary.structure.atomic_positions",
    "summary.structure.source_formula",
)
COMPARATOR_INPUT_FIELDS: Sequence[str] = (
    "formula",
    "match_group",
    "query",
    "summary.structure.cell_vectors",
    "summary.structure.atomic_positions",
)


def _load(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError(f"expected a JSON list of case objects: {path}")
    return payload


def _value(payload: Dict[str, Any], dotted_path: str) -> Any:
    value: Any = payload
    for token in dotted_path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(token)
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(base_path: Path, rebuilt_path: Path) -> Dict[str, Any]:
    base = _load(base_path)
    rebuilt = _load(rebuilt_path)
    if len(base) != len(rebuilt):
        raise ValueError(f"case-count mismatch: {len(base)} != {len(rebuilt)}")
    base_by_id = {str(case.get("id") or ""): case for case in base}
    rebuilt_by_id = {str(case.get("id") or ""): case for case in rebuilt}
    if len(base_by_id) != len(base) or len(rebuilt_by_id) != len(rebuilt):
        raise ValueError("case IDs must be unique")
    if set(base_by_id) != set(rebuilt_by_id):
        raise ValueError("base and rebuilt datasets have different case-ID sets")

    field_mismatch_counts: Dict[str, int] = {}
    samples: Dict[str, List[str]] = {}
    for field in EXACT_FIELDS:
        mismatches = [
            case_id
            for case_id in sorted(base_by_id)
            if _value(base_by_id[case_id], field) != _value(rebuilt_by_id[case_id], field)
        ]
        field_mismatch_counts[field] = len(mismatches)
        if mismatches:
            samples[field] = mismatches[:10]

    comparator_identical = all(field_mismatch_counts[field] == 0 for field in COMPARATOR_INPUT_FIELDS)
    report = {
        "base_dataset": str(base_path.as_posix()),
        "rebuilt_dataset": str(rebuilt_path.as_posix()),
        "base_sha256": _sha256(base_path),
        "rebuilt_sha256": _sha256(rebuilt_path),
        "case_count": len(base),
        "case_id_order_identical": [str(case.get("id") or "") for case in base]
        == [str(case.get("id") or "") for case in rebuilt],
        "exact_field_mismatch_counts": field_mismatch_counts,
        "mismatch_samples": samples,
        "structurematcher_and_soap_input_fields": list(COMPARATOR_INPUT_FIELDS),
        "structurematcher_and_soap_inputs_identical": comparator_identical,
        "interpretation": (
            "StructureMatcher and SOAP use the unchanged formula gate, committed structures, "
            "query flags, and match labels. Their S1 results therefore do not require "
            "recalculation when only package-native descriptors are rebuilt."
        ),
    }
    if not comparator_identical:
        raise ValueError("one or more StructureMatcher/SOAP inputs changed")
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        type=Path,
        default=Path("data/benchmark_data/public_mini_polymorph_v2_candidate_617f.json"),
    )
    parser.add_argument(
        "--rebuilt",
        type=Path,
        default=Path(
            "data/benchmark_data/public_mini_polymorph_v2_candidate_617f.independent.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/benchmark/public_mini_polymorph_v2_candidate_617f.independent_input_invariance.json"
        ),
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    report = verify(args.base, args.rebuilt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Rebuild retrieval descriptors from the committed crystal structures.

The script deliberately preserves case identifiers, source metadata, structures,
query flags, and match labels.  Only descriptors that can be recomputed from the
committed cell vectors and atomic positions are replaced.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from qe_guarded_reuse.parsing import qe_result_parser


REPORT_KEYS: Sequence[str] = (
    "reduced_formula",
    "volume_per_atom_bohr3",
    "primitive_volume_per_atom_bohr3",
    "nn_distance_median_bohr",
    "coordination_proxy_median",
    "spacegroup_number",
    "crystal_system",
    "fingerprint_v1",
)
CHANGE_KEYS: Sequence[str] = (
    "crystal_system",
    "fingerprint_v1",
    "primitive_volume_per_atom_bohr3",
    "spacegroup_number",
)
CHANGED_KEY_DISPLAY_ORDER: Sequence[str] = (
    "primitive_volume_per_atom_bohr3",
    "spacegroup_number",
    "crystal_system",
    "fingerprint_v1",
)


def _load_cases(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError(f"expected a JSON list of case objects: {path}")
    return payload


def _descriptor_view(descriptors: Dict[str, Any]) -> Dict[str, Any]:
    return {key: descriptors.get(key) for key in REPORT_KEYS}


def rebuild_cases(cases: Sequence[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rebuilt: List[Dict[str, Any]] = []
    change_counts = {key: 0 for key in CHANGE_KEYS}
    sample_changes: List[Dict[str, Any]] = []

    for source_case in cases:
        case = copy.deepcopy(source_case)
        summary = case.get("summary")
        structure = summary.get("structure") if isinstance(summary, dict) else None
        if not isinstance(structure, dict):
            raise ValueError(f"case {case.get('id')!r} has no summary.structure object")
        cell_vectors = structure.get("cell_vectors")
        atomic_positions = structure.get("atomic_positions")
        if not isinstance(cell_vectors, list) or not isinstance(atomic_positions, list):
            raise ValueError(f"case {case.get('id')!r} lacks a complete committed structure")

        previous = structure.get("descriptors")
        old_descriptors = previous if isinstance(previous, dict) else {}
        atoms = qe_result_parser._build_ase_atoms(cell_vectors, atomic_positions)  # noqa: SLF001
        if atoms is None:
            raise ValueError(f"case {case.get('id')!r} cannot be converted to an ASE structure")
        # The independent reconstruction targets symmetry/canonical descriptors.
        # Local geometric descriptors are retained because they were already
        # computed directly from the same committed structure.
        new_descriptors = dict(old_descriptors)
        new_descriptors.update(
            qe_result_parser._compute_symmetry_and_canonical_descriptors(atoms)  # noqa: SLF001
        )
        structure["descriptors"] = new_descriptors
        case["reduced_formula"] = new_descriptors.get("reduced_formula")
        metadata = case.get("metadata") if isinstance(case.get("metadata"), dict) else {}
        metadata = dict(metadata)
        metadata["descriptor_provenance"] = "jarvis_raw_independent"
        metadata["independent_symmetry_mode"] = "spglib_or_cell_fallback"
        case["metadata"] = metadata

        changed_keys = [
            key
            for key in CHANGED_KEY_DISPLAY_ORDER
            if old_descriptors.get(key) != new_descriptors.get(key)
        ]
        for key in changed_keys:
            change_counts[key] += 1
        if changed_keys and len(sample_changes) < 10:
            source = case.get("source") if isinstance(case.get("source"), dict) else {}
            sample_changes.append(
                {
                    "case_id": str(case.get("id") or ""),
                    "source_entry_id": str(source.get("entry_id") or ""),
                    "changed_keys": changed_keys,
                    "old": _descriptor_view(old_descriptors),
                    "new": _descriptor_view(new_descriptors),
                }
            )
        rebuilt.append(case)

    with_spacegroup = sum(
        1
        for case in rebuilt
        if ((case.get("summary") or {}).get("structure") or {}).get("descriptors", {}).get(
            "spacegroup_number"
        )
        is not None
    )
    with_fingerprint = sum(
        1
        for case in rebuilt
        if isinstance(
            ((case.get("summary") or {}).get("structure") or {}).get("descriptors", {}).get(
                "fingerprint_v1"
            ),
            list,
        )
    )
    report = {
        "input_case_count": len(cases),
        "rebuilt_case_count": len(rebuilt),
        "spglib_available": qe_result_parser.spglib is not None,
        "source_symmetry_fallback_enabled": False,
        "cases_using_source_symmetry_fallback": 0,
        "cases_with_spacegroup": with_spacegroup,
        "cases_with_fingerprint": with_fingerprint,
        "descriptor_change_counts": change_counts,
        "sample_changes": sample_changes,
    }
    return rebuilt, report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/benchmark_data/public_mini_polymorph_v2_candidate_617f.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/benchmark_data/public_mini_polymorph_v2_candidate_617f.independent.json"
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(
            "data/benchmark/public_mini_polymorph_v2_candidate_617f.independent_report.json"
        ),
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    rebuilt, report = rebuild_cases(_load_cases(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rebuilt, indent=2) + "\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

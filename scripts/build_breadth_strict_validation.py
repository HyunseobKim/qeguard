from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


RELEASE_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = RELEASE_ROOT / "data" / "artifacts" / "operational_validation"
CASE_MATRIX_PATH = ARTIFACT_DIR / "polymorph_family_breadth_case_matrix.json"
FIXTURE_LIBRARY_PATH = ARTIFACT_DIR / "polymorph_family_breadth_fixture_library.json"
MANIFEST_PATH = ARTIFACT_DIR / "polymorph_family_breadth_execution_manifest.json"

TRANSFER_FIELDS = [
    "ecutwfc_Ry",
    "ecutrho_Ry",
    "occupation_strategy",
    "smearing",
    "degauss_Ry",
    "kgrid",
]


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _pseudo_identity(element: str, input_dft: str) -> dict[str, str]:
    token = hashlib.sha256(
        f"breadth-strict-v1|{element}|{input_dft}".encode("utf-8")
    ).hexdigest()
    return {
        "filename": f"{element}.synthetic-{input_dft}.UPF",
        "sha256": token,
    }


def _method_signature(*, formula: str, input_dft: str) -> dict[str, Any]:
    species_by_formula = {
        "SiO2": ("Si", "O"),
        "GeO2": ("Ge", "O"),
        "ZrO2": ("Zr", "O"),
    }
    species = species_by_formula.get(formula)
    if species is None:
        raise ValueError(f"unsupported breadth fixture formula: {formula}")
    return {
        "code": "Quantum ESPRESSO pw.x",
        "input_dft": input_dft,
        "pseudopotentials": {
            element: _pseudo_identity(element, input_dft) for element in species
        },
        "spin_mode": "nonmagnetic",
        "spin_orbit": False,
        "assume_isolated": None,
        "tot_charge": 0.0,
        "vdw_correction": None,
    }


def _objective_and_profile(
    workflow_context: str,
    *,
    verified: bool,
) -> tuple[str, dict[str, Any]]:
    verification_status = "verified" if verified else "unverified"
    if workflow_context == "qe_relax":
        return (
            "forces",
            {
                "tier": "standard",
                "force_tolerance_eV_per_A": 0.01,
                "verification_status": verification_status,
            },
        )
    if workflow_context == "qe_phonon":
        return (
            "phonons",
            {
                "tier": "standard",
                "phonon_tolerance_cm-1": 2.0,
                "verification_status": verification_status,
            },
        )
    if workflow_context in {"qe_dos", "qe_bands_prep"}:
        return (
            "dos" if workflow_context == "qe_dos" else "bands",
            {
                "tier": "standard",
                "verification_status": verification_status,
            },
        )
    return (
        "total_energy",
        {
            "tier": "high_accuracy",
            "energy_tolerance_meV_per_atom": 1.0,
            "verification_status": verification_status,
        },
    )


def _enrich_candidate(
    candidate: dict[str, Any],
    *,
    structure_fixture: dict[str, Any],
) -> dict[str, Any]:
    enriched = copy.deepcopy(candidate)
    bundle = enriched.get("parameter_bundle") or {}
    input_dft = str(bundle.get("xc_functional") or "").strip()
    formula = str(enriched.get("formula") or structure_fixture.get("formula") or "").strip()
    workflow_context = str(enriched.get("workflow_context") or "").strip()
    objective, profile = _objective_and_profile(
        workflow_context,
        verified=bool(enriched.get("converged")),
    )
    enriched["method_signature"] = _method_signature(
        formula=formula,
        input_dft=input_dft,
    )
    enriched["scientific_objective"] = objective
    enriched["accuracy_profile"] = profile
    enriched["structure_fixture"] = copy.deepcopy(structure_fixture)
    return enriched


def _preferred_candidate(
    case: dict[str, Any],
    candidates: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    expected_source = str(case.get("expected_source") or "").strip()
    if expected_source:
        return candidates[expected_source]
    query_workflow = str((case.get("query") or {}).get("workflow_context") or "").strip()
    for candidate_id in case.get("candidate_pool") or []:
        candidate = candidates[str(candidate_id)]
        if str(candidate.get("workflow_context") or "").strip() == query_workflow:
            return candidate
    candidate_pool = list(case.get("candidate_pool") or [])
    if not candidate_pool:
        raise ValueError(f"case has no candidate pool: {case.get('case_id')}")
    return candidates[str(candidate_pool[0])]


def main() -> int:
    matrix = _read(CASE_MATRIX_PATH)
    fixtures = _read(FIXTURE_LIBRARY_PATH)
    candidate_structures = fixtures.get("candidate_fixtures") or {}
    raw_candidates = fixtures.get("candidate_precedents") or {}

    candidates: dict[str, dict[str, Any]] = {}
    for candidate_id, candidate in raw_candidates.items():
        fixture_key = str(candidate.get("fixture_key") or "").strip()
        if fixture_key not in candidate_structures:
            raise ValueError(f"missing structure fixture for {candidate_id}: {fixture_key}")
        candidates[candidate_id] = _enrich_candidate(
            candidate,
            structure_fixture=candidate_structures[fixture_key],
        )

    cases: list[dict[str, Any]] = []
    query_fixtures = fixtures.get("query_fixtures") or {}
    for original in matrix.get("cases") or []:
        case = copy.deepcopy(original)
        query = case.get("query") or {}
        workflow_context = str(query.get("workflow_context") or "").strip()
        preferred = _preferred_candidate(case, candidates)
        objective, profile = _objective_and_profile(workflow_context, verified=True)
        query["method_signature"] = copy.deepcopy(preferred["method_signature"])
        query["scientific_objective"] = objective
        query["accuracy_profile"] = profile
        query["require_compatibility_metadata"] = True
        case["query"] = query

        if objective not in {"total_energy", "forces", "phonons"}:
            case["group"] = "objective_compatibility_guard"
            case["expected_source"] = ""
            case["transfer_mode"] = "abstain"
            case["safe_fields"] = []
            case["unsafe_fields"] = list(TRANSFER_FIELDS)
            case["success_criteria"] = (
                f"Strict policy must abstain because {objective} is recorded but not "
                "quantitatively supported by the release policy."
            )
        elif str(case.get("transfer_mode") or "") == "abstain":
            case["safe_fields"] = []
            case["unsafe_fields"] = list(TRANSFER_FIELDS)
        else:
            case["safe_fields"] = list(TRANSFER_FIELDS)
            case["unsafe_fields"] = []

        query_fixture_key = str(case.get("query_fixture_key") or "").strip()
        resolved = copy.deepcopy(case)
        resolved["query_fixture"] = copy.deepcopy(query_fixtures[query_fixture_key])
        resolved["candidate_precedents"] = {
            str(candidate_id): copy.deepcopy(candidates[str(candidate_id)])
            for candidate_id in case.get("candidate_pool") or []
        }
        cases.append(resolved)

    matrix["study_id"] = "polymorph_family_breadth_v2_strict"
    matrix["global_field_policy"] = {
        "candidate_fields": list(TRANSFER_FIELDS),
        "strict_compatibility_metadata_required": True,
        "method_choices_are_target_declared": True,
        "quantitatively_supported_objectives": ["forces", "phonons", "total_energy"],
        "default_abstention_rule": (
            "Abstain on explicit quality failure, incompatible method or objective, "
            "or missing quantitative accuracy evidence."
        ),
        "note": (
            "Pseudo SHA-256 values are deterministic synthetic identity tokens used "
            "to test exact matching; they are not claims about physical files."
        ),
    }
    matrix["cases"] = [
        {key: copy.deepcopy(value) for key, value in case.items() if key not in {"query_fixture", "candidate_precedents"}}
        for case in cases
    ]
    fixtures["study_id"] = matrix["study_id"]
    fixtures["candidate_precedents"] = candidates

    group_counts = Counter(str(case.get("group") or "") for case in cases)
    family_counts = Counter(str(case.get("family") or "") for case in cases)
    manifest = {
        "study_id": matrix["study_id"],
        "source_files": {
            "case_matrix_json": "artifacts/operational_validation/polymorph_family_breadth_case_matrix.json",
            "fixture_library_json": "artifacts/operational_validation/polymorph_family_breadth_fixture_library.json",
        },
        "counts": {
            "cases": len(cases),
            "groups": dict(sorted(group_counts.items())),
            "families": dict(sorted(family_counts.items())),
            "candidate_precedents": len(candidates),
        },
        "evaluation_note": (
            "This synthetic SiO2/ZrO2 breadth evaluation replays the current strict "
            "release policy with explicit method, objective, and quantitative-accuracy "
            "metadata. It is a controlled family-breadth check, not a deployment estimate."
        ),
        "cases": cases,
    }

    _write(CASE_MATRIX_PATH, matrix)
    _write(FIXTURE_LIBRARY_PATH, fixtures)
    _write(MANIFEST_PATH, manifest)
    print(f"wrote {len(cases)} strict breadth cases across {len(group_counts)} groups")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

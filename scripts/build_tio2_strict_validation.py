from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


RELEASE_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = RELEASE_ROOT / "data" / "artifacts" / "operational_validation"
CASE_MATRIX_PATH = ARTIFACT_DIR / "tio2_autofill_case_matrix.json"
FIXTURE_LIBRARY_PATH = ARTIFACT_DIR / "tio2_autofill_fixture_library.json"
MANIFEST_PATH = ARTIFACT_DIR / "tio2_autofill_execution_manifest.json"

SUPPORTED_OBJECTIVES = {"total_energy", "forces", "phonons"}
NUMERICAL_FIELDS = [
    "ecutwfc_Ry",
    "ecutrho_Ry",
    "occupation_strategy",
    "smearing",
    "degauss_Ry",
    "kgrid",
]
ALL_CANDIDATE_FIELDS = ["xc_functional", *NUMERICAL_FIELDS]


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _fixture_sha(label: str) -> str:
    return hashlib.sha256(f"qe-guarded-reuse-synthetic-fixture:{label}".encode()).hexdigest()


def _method_signature(functional: str) -> dict[str, Any]:
    token = str(functional or "PBE").strip() or "PBE"
    return {
        "code": "Quantum ESPRESSO pw.x",
        "input_dft": token,
        "pseudopotentials": {
            "Ti": {
                "filename": f"Ti.synthetic-{token}.UPF",
                "sha256": _fixture_sha(f"Ti:{token}"),
            },
            "O": {
                "filename": f"O.synthetic-{token}.UPF",
                "sha256": _fixture_sha(f"O:{token}"),
            },
        },
        "spin_mode": "nonmagnetic",
        "spin_orbit": False,
        "assume_isolated": None,
        "tot_charge": 0.0,
        "vdw_correction": None,
    }


def _objective_for_workflow(workflow: str) -> str:
    return {
        "qe_relax": "forces",
        "qe_dos": "dos",
        "qe_bands_prep": "band_structure",
        "qe_phonon": "phonons",
    }.get(str(workflow), "total_energy")


def _accuracy_profile(objective: str, quality_state: str) -> dict[str, Any]:
    quality = str(quality_state or "good").strip().lower()
    if objective == "forces":
        return {
            "tier": "standard",
            "force_tolerance_eV_per_A": 0.01,
            "verification_status": "verified" if quality == "good" else "unverified",
        }
    if objective == "phonons":
        return {
            "tier": "standard",
            "phonon_tolerance_cm-1": 2.0,
            "verification_status": "verified" if quality == "good" else "unverified",
        }
    if objective == "total_energy":
        if quality == "underconverged":
            return {
                "tier": "screening",
                "energy_tolerance_meV_per_atom": 25.0,
                "verification_status": "verified",
            }
        return {
            "tier": "high_accuracy" if quality == "good" else "screening",
            "energy_tolerance_meV_per_atom": 1.0 if quality == "good" else 25.0,
            "verification_status": "verified" if quality == "good" else "unverified",
        }
    return {
        "tier": "standard",
        "verification_status": "unverified",
    }


def _enrich_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    enriched = copy.deepcopy(candidate)
    bundle = enriched.get("parameter_bundle") or {}
    functional = str(bundle.get("xc_functional") or "PBE")
    workflow = str(enriched.get("workflow_context") or "qe_bulk_scf")
    objective = _objective_for_workflow(workflow)
    enriched.setdefault("method_signature", _method_signature(functional))
    enriched.setdefault("scientific_objective", objective)
    enriched.setdefault(
        "accuracy_profile",
        _accuracy_profile(objective, str(enriched.get("quality_state") or "good")),
    )
    return enriched


def _target_accuracy(objective: str) -> dict[str, Any]:
    return _accuracy_profile(objective, "good")


def _query_with_metadata(
    query: dict[str, Any],
    *,
    method_signature: dict[str, Any],
    objective: str | None = None,
    accuracy_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    enriched = copy.deepcopy(query)
    selected_objective = objective or _objective_for_workflow(str(enriched.get("workflow_context") or ""))
    enriched["method_signature"] = copy.deepcopy(method_signature)
    enriched["scientific_objective"] = selected_objective
    enriched["accuracy_profile"] = copy.deepcopy(
        accuracy_profile if accuracy_profile is not None else _target_accuracy(selected_objective)
    )
    enriched["require_compatibility_metadata"] = True
    return enriched


def _candidate_for_query(case: dict[str, Any], candidates: dict[str, Any]) -> dict[str, Any]:
    expected = str(case.get("expected_source") or "")
    if expected and expected in candidates:
        return candidates[expected]
    query_polymorph = str((case.get("query") or {}).get("polymorph") or "")
    for candidate_id in case.get("candidate_pool") or []:
        candidate = candidates[candidate_id]
        if str(candidate.get("polymorph") or "") == query_polymorph:
            return candidate
    return candidates[(case.get("candidate_pool") or [])[0]]


def _retrofit_existing_cases(
    cases: list[dict[str, Any]],
    candidates: dict[str, Any],
) -> list[dict[str, Any]]:
    retrofitted: list[dict[str, Any]] = []
    for original in cases:
        if str(original.get("case_id") or "").startswith("tio2_strict_"):
            continue
        case = copy.deepcopy(original)
        basis = _candidate_for_query(case, candidates)
        objective = _objective_for_workflow(str((case.get("query") or {}).get("workflow_context") or ""))
        case["query"] = _query_with_metadata(
            case.get("query") or {},
            method_signature=basis["method_signature"],
            objective=objective,
        )
        case["safe_fields"] = [
            field for field in (case.get("safe_fields") or []) if field != "xc_functional"
        ]
        if str(case.get("group") or "") == "cell_representation_partial_transfer":
            case["safe_fields"] = [
                "ecutwfc_Ry",
                "ecutrho_Ry",
                "occupation_strategy",
                "smearing",
                "degauss_Ry",
            ]
            case["unsafe_fields"] = ["kgrid"]

        unsupported_target = objective not in SUPPORTED_OBJECTIVES
        cross_objective_only_source = case.get("case_id") == "tio2_brookite_dos_source_for_scf_partial"
        if unsupported_target or cross_objective_only_source:
            case["group"] = "objective_compatibility_guard"
            case["expected_source"] = ""
            case["transfer_mode"] = "abstain"
            case["safe_fields"] = []
            case["unsafe_fields"] = list(ALL_CANDIDATE_FIELDS)
            case["success_criteria"] = (
                "Strict reuse must abstain because the requested objective is not quantitatively "
                "supported or the available source carries evidence for a different objective."
            )
        retrofitted.append(case)
    return retrofitted


def _case(
    *,
    case_id: str,
    group: str,
    query_fixture_id: str,
    query: dict[str, Any],
    candidate_pool: list[str],
    expected_source: str,
    transfer_mode: str,
    success_criteria: str,
) -> dict[str, Any]:
    abstain = transfer_mode == "abstain"
    return {
        "case_id": case_id,
        "group": group,
        "query": query,
        "query_fixture_id": query_fixture_id,
        "candidate_pool": candidate_pool,
        "expected_source": expected_source,
        "transfer_mode": transfer_mode,
        "safe_fields": [] if abstain else list(NUMERICAL_FIELDS),
        "unsafe_fields": list(ALL_CANDIDATE_FIELDS) if abstain else [],
        "success_criteria": success_criteria,
    }


def _strict_cases(candidates: dict[str, Any]) -> list[dict[str, Any]]:
    query_base = {
        "formula": "TiO2",
        "polymorph": "anatase",
        "representation": "primitive",
        "workflow_context": "qe_bulk_scf",
    }
    pbe_method = copy.deepcopy(candidates["anatase_scf_reference_A"]["method_signature"])
    standard_energy = {
        "tier": "standard",
        "energy_tolerance_meV_per_atom": 2.0,
        "verification_status": "verified",
    }
    high_energy = {
        "tier": "high_accuracy",
        "energy_tolerance_meV_per_atom": 1.0,
        "verification_status": "verified",
    }
    force_profile = {
        "tier": "standard",
        "force_tolerance_eV_per_A": 0.01,
        "verification_status": "verified",
    }
    phonon_profile = {
        "tier": "standard",
        "phonon_tolerance_cm-1": 2.0,
        "verification_status": "verified",
    }

    return [
        _case(
            case_id="tio2_strict_method_exact_positive",
            group="method_signature_guard",
            query_fixture_id="anatase_primitive",
            query=_query_with_metadata(query_base, method_signature=pbe_method, accuracy_profile=standard_energy),
            candidate_pool=["anatase_scf_reference_A"],
            expected_source="anatase_scf_reference_A",
            transfer_mode="full",
            success_criteria="An exact target-declared method may reuse verified numerical starting values; XC itself is not authored by the source.",
        ),
        _case(
            case_id="tio2_strict_method_xc_rerank",
            group="method_signature_guard",
            query_fixture_id="anatase_primitive",
            query=_query_with_metadata(query_base, method_signature=pbe_method, accuracy_profile=standard_energy),
            candidate_pool=["anatase_pbesol_method_trap_A", "anatase_scf_reference_A"],
            expected_source="anatase_scf_reference_A",
            transfer_mode="full",
            success_criteria="A structurally close PBEsol source is rejected and the compatible PBE source is selected.",
        ),
        _case(
            case_id="tio2_strict_method_pseudo_mismatch_abstain",
            group="method_signature_guard",
            query_fixture_id="anatase_primitive",
            query=_query_with_metadata(query_base, method_signature=pbe_method, accuracy_profile=standard_energy),
            candidate_pool=["anatase_pseudo_mismatch_trap_A"],
            expected_source="",
            transfer_mode="abstain",
            success_criteria="The same XC and structure do not authorize cutoff reuse when the Ti pseudopotential identity differs.",
        ),
        _case(
            case_id="tio2_strict_method_missing_metadata_abstain",
            group="method_signature_guard",
            query_fixture_id="anatase_primitive",
            query=_query_with_metadata(query_base, method_signature=pbe_method, accuracy_profile=standard_energy),
            candidate_pool=["anatase_missing_method_metadata_A"],
            expected_source="",
            transfer_mode="abstain",
            success_criteria="Strict mode treats a legacy source without method identity as insufficient evidence.",
        ),
        _case(
            case_id="tio2_strict_objective_exact_energy_positive",
            group="objective_compatibility_guard",
            query_fixture_id="anatase_primitive",
            query=_query_with_metadata(query_base, method_signature=pbe_method, objective="total_energy", accuracy_profile=standard_energy),
            candidate_pool=["anatase_scf_reference_A"],
            expected_source="anatase_scf_reference_A",
            transfer_mode="full",
            success_criteria="A total-energy target may use a method-compatible source with verified total-energy evidence.",
        ),
        _case(
            case_id="tio2_strict_objective_force_rerank",
            group="objective_compatibility_guard",
            query_fixture_id="anatase_primitive",
            query=_query_with_metadata(
                {**query_base, "workflow_context": "qe_relax"},
                method_signature=pbe_method,
                objective="forces",
                accuracy_profile=force_profile,
            ),
            candidate_pool=["anatase_scf_reference_A", "anatase_force_reference_A"],
            expected_source="anatase_force_reference_A",
            transfer_mode="full",
            success_criteria="A force target selects force-verified evidence rather than a structurally identical energy record.",
        ),
        _case(
            case_id="tio2_strict_objective_energy_to_phonon_abstain",
            group="objective_compatibility_guard",
            query_fixture_id="anatase_primitive",
            query=_query_with_metadata(
                {**query_base, "workflow_context": "qe_phonon"},
                method_signature=pbe_method,
                objective="phonons",
                accuracy_profile=phonon_profile,
            ),
            candidate_pool=["anatase_scf_reference_A"],
            expected_source="",
            transfer_mode="abstain",
            success_criteria="SCF total-energy evidence is not treated as phonon convergence evidence.",
        ),
        _case(
            case_id="tio2_strict_objective_missing_metadata_abstain",
            group="objective_compatibility_guard",
            query_fixture_id="anatase_primitive",
            query=_query_with_metadata(query_base, method_signature=pbe_method, objective="total_energy", accuracy_profile=standard_energy),
            candidate_pool=["anatase_missing_objective_metadata_A"],
            expected_source="",
            transfer_mode="abstain",
            success_criteria="Strict mode does not infer a physical objective from structural similarity alone.",
        ),
        _case(
            case_id="tio2_strict_accuracy_high_to_standard_positive",
            group="accuracy_directionality_guard",
            query_fixture_id="anatase_primitive",
            query=_query_with_metadata(query_base, method_signature=pbe_method, accuracy_profile=standard_energy),
            candidate_pool=["anatase_scf_reference_A"],
            expected_source="anatase_scf_reference_A",
            transfer_mode="full",
            success_criteria="Verified evidence stricter than the target tolerance is directionally reusable.",
        ),
        _case(
            case_id="tio2_strict_accuracy_screening_rerank",
            group="accuracy_directionality_guard",
            query_fixture_id="anatase_primitive",
            query=_query_with_metadata(query_base, method_signature=pbe_method, accuracy_profile=high_energy),
            candidate_pool=["anatase_screening_accuracy_trap_A", "anatase_scf_reference_A"],
            expected_source="anatase_scf_reference_A",
            transfer_mode="full",
            success_criteria="A screening-tier source is bypassed in favor of verified 1 meV/atom evidence.",
        ),
        _case(
            case_id="tio2_strict_accuracy_loose_tolerance_abstain",
            group="accuracy_directionality_guard",
            query_fixture_id="anatase_primitive",
            query=_query_with_metadata(query_base, method_signature=pbe_method, accuracy_profile=high_energy),
            candidate_pool=["anatase_loose_tolerance_trap_A"],
            expected_source="",
            transfer_mode="abstain",
            success_criteria="A matching tier label cannot override a quantitatively looser energy tolerance.",
        ),
        _case(
            case_id="tio2_strict_accuracy_unverified_abstain",
            group="accuracy_directionality_guard",
            query_fixture_id="anatase_primitive",
            query=_query_with_metadata(query_base, method_signature=pbe_method, accuracy_profile=high_energy),
            candidate_pool=["anatase_unverified_accuracy_trap_A"],
            expected_source="",
            transfer_mode="abstain",
            success_criteria="A high-accuracy label without verified evidence is insufficient for a verified target.",
        ),
    ]


def _add_strict_candidates(candidates: dict[str, Any]) -> None:
    base = copy.deepcopy(candidates["anatase_scf_reference_A"])

    pbesol = copy.deepcopy(base)
    pbesol["parameter_bundle"]["xc_functional"] = "PBEsol"
    pbesol["method_signature"] = _method_signature("PBEsol")
    candidates["anatase_pbesol_method_trap_A"] = pbesol

    pseudo_mismatch = copy.deepcopy(base)
    pseudo_mismatch["method_signature"]["pseudopotentials"]["Ti"] = {
        "filename": "Ti.synthetic-alternative-PBE.UPF",
        "sha256": _fixture_sha("Ti:PBE:alternative"),
    }
    candidates["anatase_pseudo_mismatch_trap_A"] = pseudo_mismatch

    missing_method = copy.deepcopy(base)
    missing_method.pop("method_signature", None)
    candidates["anatase_missing_method_metadata_A"] = missing_method

    force_reference = copy.deepcopy(base)
    force_reference["workflow_context"] = "qe_relax"
    force_reference["scientific_objective"] = "forces"
    force_reference["accuracy_profile"] = _accuracy_profile("forces", "good")
    candidates["anatase_force_reference_A"] = force_reference

    missing_objective = copy.deepcopy(base)
    missing_objective.pop("scientific_objective", None)
    candidates["anatase_missing_objective_metadata_A"] = missing_objective

    screening = copy.deepcopy(base)
    screening["accuracy_profile"] = {
        "tier": "screening",
        "energy_tolerance_meV_per_atom": 25.0,
        "verification_status": "verified",
    }
    candidates["anatase_screening_accuracy_trap_A"] = screening

    loose = copy.deepcopy(base)
    loose["accuracy_profile"] = {
        "tier": "high_accuracy",
        "energy_tolerance_meV_per_atom": 5.0,
        "verification_status": "verified",
    }
    candidates["anatase_loose_tolerance_trap_A"] = loose

    unverified = copy.deepcopy(base)
    unverified["accuracy_profile"] = {
        "tier": "high_accuracy",
        "energy_tolerance_meV_per_atom": 1.0,
        "verification_status": "unverified",
    }
    candidates["anatase_unverified_accuracy_trap_A"] = unverified


def main() -> int:
    matrix = _read(CASE_MATRIX_PATH)
    fixtures = _read(FIXTURE_LIBRARY_PATH)
    previous_manifest = _read(MANIFEST_PATH)
    fixture_id_by_case = {
        str(case.get("case_id") or ""): str(case.get("query_fixture_id") or "")
        for case in previous_manifest.get("cases") or []
    }
    source_cases = copy.deepcopy(matrix.get("cases") or [])
    for case in source_cases:
        if not case.get("query_fixture_id"):
            case["query_fixture_id"] = fixture_id_by_case.get(str(case.get("case_id") or ""))
        if not case.get("query_fixture_id"):
            raise ValueError(f"missing query_fixture_id for {case.get('case_id')}")
    candidates = {
        candidate_id: _enrich_candidate(candidate)
        for candidate_id, candidate in (fixtures.get("candidate_precedents") or {}).items()
        if candidate_id not in {
            "anatase_pbesol_method_trap_A",
            "anatase_pseudo_mismatch_trap_A",
            "anatase_missing_method_metadata_A",
            "anatase_force_reference_A",
            "anatase_missing_objective_metadata_A",
            "anatase_screening_accuracy_trap_A",
            "anatase_loose_tolerance_trap_A",
            "anatase_unverified_accuracy_trap_A",
        }
    }
    _add_strict_candidates(candidates)

    existing_cases = _retrofit_existing_cases(source_cases, candidates)
    cases = [*existing_cases, *_strict_cases(candidates)]

    matrix["study_id"] = "tio2_autofill_main_text_v2_strict"
    matrix["main_text_policy"]["case_groups"] = sorted({case["group"] for case in cases})
    matrix["global_field_policy"].update(
        {
            "strict_compatibility_metadata_required": True,
            "method_choices_are_target_declared": True,
            "quantitatively_supported_objectives": sorted(SUPPORTED_OBJECTIVES),
            "note": (
                "Pseudo SHA-256 values in this synthetic matrix are deterministic identity tokens, "
                "not claims about physical pseudopotential files."
            ),
        }
    )
    matrix["cases"] = cases
    fixtures["candidate_precedents"] = candidates

    required_query_ids = list(dict.fromkeys(str(case["query_fixture_id"]) for case in cases))
    required_candidate_ids = list(
        dict.fromkeys(
            str(candidate_id)
            for case in cases
            for candidate_id in case.get("candidate_pool") or []
        )
    )
    query_fixtures = fixtures.get("query_fixtures") or {}
    manifest_cases = []
    for case in cases:
        resolved = copy.deepcopy(case)
        resolved["query_fixture"] = copy.deepcopy(query_fixtures[case["query_fixture_id"]])
        resolved["candidate_precedents"] = {
            candidate_id: copy.deepcopy(candidates[candidate_id])
            for candidate_id in case.get("candidate_pool") or []
        }
        manifest_cases.append(resolved)

    group_counts = Counter(str(case["group"]) for case in cases)
    manifest = {
        "study_id": matrix["study_id"],
        "source_files": {
            "case_matrix_json": "artifacts/operational_validation/tio2_autofill_case_matrix.json",
            "fixture_library_json": "artifacts/operational_validation/tio2_autofill_fixture_library.json",
        },
        "counts": {
            "cases": len(cases),
            "groups": dict(sorted(group_counts.items())),
            "query_fixtures": len(required_query_ids),
            "candidate_precedents": len(required_candidate_ids),
        },
        "required_query_fixture_ids": required_query_ids,
        "required_candidate_precedent_ids": required_candidate_ids,
        "notes": (
            "All cases exercise strict method, objective, and accuracy metadata. "
            "Unsupported objectives conservatively abstain."
        ),
        "cases": manifest_cases,
    }

    _write(CASE_MATRIX_PATH, matrix)
    _write(FIXTURE_LIBRARY_PATH, fixtures)
    _write(MANIFEST_PATH, manifest)
    print(f"wrote {len(cases)} strict TiO2 cases across {len(group_counts)} groups")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RELEASE_ROOT = ROOT.parents[1]
sys.path.insert(0, str(RELEASE_ROOT / "src"))

from qe_guarded_reuse.policy.autofill import (  # noqa: E402
    build_parameter_bundle,
    derive_kgrid_from_reciprocal_spacing,
    evaluate_autofill_candidate_quality,
    infer_autofill_mask_reasons,
)
from run_study import _structures  # noqa: E402


RESULTS_DIR = ROOT / "results"
ALL_NUMERICAL_FIELDS = {
    "ecutwfc_Ry",
    "ecutrho_Ry",
    "kgrid",
    "smearing",
    "degauss_Ry",
    "occupation_strategy",
}


def _read(name: str) -> dict[str, Any]:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def _record(
    row: dict[str, Any],
    *,
    structure: dict[str, Any],
    converged: bool,
    objective: str,
    accuracy_profile: dict[str, Any],
) -> dict[str, Any]:
    return {
        "structure": structure,
        "method_signature": row["method_signature"],
        "scientific_objective": objective,
        "accuracy_profile": accuracy_profile,
        "calculation": {
            "xc_functional": "PBE",
            "ecutwfc_Ry": row.get("ecutwfc_Ry"),
            "ecutrho_Ry": row.get("ecutrho_Ry"),
            "kgrid": row.get("kgrid"),
            "smearing": row.get("smearing"),
            "degauss_Ry": row.get("degauss_Ry"),
            "occupation_strategy": row.get("occupations"),
        },
        "result": {"converged": converged},
        "quality": {"reliability": "high" if converged else "low"},
        "warning_count": 0,
    }


def _structure(formula: str, atom_count: int, primitive_count: int, spacegroup: int) -> dict[str, Any]:
    return {
        "formula": formula,
        "descriptors": {
            "reduced_formula": formula,
            "atom_count": atom_count,
            "primitive_atom_count": primitive_count,
            "spacegroup_number": spacegroup,
        },
    }


def _case_decision(case: dict[str, Any]) -> dict[str, Any]:
    candidate = case["candidate"]
    bundle = build_parameter_bundle(candidate)
    available = sorted(key for key, value in bundle.items() if value not in (None, "", []))
    naive_unsafe = sorted(set(available) & set(case["unsafe_fields"]))
    quality = evaluate_autofill_candidate_quality(
        candidate,
        requested_method_signature=case["requested_method_signature"],
        requested_scientific_objective=case["requested_objective"],
        requested_accuracy_profile=case["requested_accuracy_profile"],
        require_compatibility_metadata=True,
    )
    if quality["status"] == "fail":
        mask_reasons = {field: "strict_compatibility_or_quality_failure" for field in available}
        guarded_transferred: list[str] = []
    else:
        mask_reasons = infer_autofill_mask_reasons(
            structure_payload=case["target_structure"],
            candidate_record=candidate,
            requested_workflow_context={},
            requested_method_signature=case["requested_method_signature"],
            requested_scientific_objective=case["requested_objective"],
            requested_accuracy_profile=case["requested_accuracy_profile"],
            require_compatibility_metadata=True,
        )
        guarded_transferred = sorted(set(available) - set(mask_reasons))
    guarded_unsafe = sorted(set(guarded_transferred) & set(case["unsafe_fields"]))
    derived = None
    if case.get("kgrid_derivation") and "kgrid" in mask_reasons:
        derivation = case["kgrid_derivation"]
        derived = derive_kgrid_from_reciprocal_spacing(**derivation)
    return {
        "case_id": case["case_id"],
        "evidence_type": case["evidence_type"],
        "why_unsafe": case["why_unsafe"],
        "observed_consequence": case["observed_consequence"],
        "eligible_fields": case["eligible_fields"],
        "unsafe_fields": case["unsafe_fields"],
        "naive_top1_copy": {
            "transferred_fields": available,
            "unsafe_fields_transferred": naive_unsafe,
            "unsafe_approval": bool(naive_unsafe),
        },
        "qeguard_strict": {
            "quality_and_compatibility": quality,
            "transferred_fields": guarded_transferred,
            "withheld_fields": sorted(mask_reasons),
            "withheld_reasons": mask_reasons,
            "derived_kgrid_fallback": derived,
            "unsafe_fields_transferred": guarded_unsafe,
            "unsafe_approval": bool(guarded_unsafe),
            "transfer_mode": (
                "abstain"
                if not guarded_transferred and derived is None
                else "partial_with_derived_initial_value"
                if derived is not None
                else "partial"
            ),
        },
    }


def main() -> int:
    pilot = _read("pilot_raw_results.json")
    rows = {str(row["task_id"]): row for row in pilot["cases"]}
    analysis = _read("pilot_analysis.json")
    tio2 = _read("tio2_raw_results.json")
    tio2_rows = {str(row["task_id"]): row for row in tio2["cases"]}
    tio2_analysis = _read("tio2_extension_analysis.json")
    trap = _read("nonconverged_trap_result.json")
    structures = _structures()
    si_primitive = _structure("Si", 2, 2, 227)
    si_conventional = _structure("Si", 8, 2, 227)
    mgo = _structure("MgO", 2, 2, 225)
    al = _structure("Al", 1, 1, 225)
    mos2_primitive = _structure("MoS2", 3, 3, 194)
    mos2_supercell = _structure("MoS2", 12, 3, 194)
    tio2_primitive = _structure("TiO2", 6, 6, 141)
    tio2_conventional = _structure("TiO2", 12, 6, 141)

    si_reference = rows["si_primitive_ecut_1.4"]
    si_low = rows["si_primitive_ecut_0.6"]
    mgo_low = rows["mgo_force_ecut_0.25"]
    al_dos = rows["al_dos_tetrahedra"]
    mos2_source = rows["mos2_primitive_k6"]
    tio2_source = tio2_rows["tio2_primitive_ecut_1.20"]
    tio2_low = tio2_rows["tio2_primitive_ecut_0.50"]
    tio2_low_error = next(
        float(row["error"])
        for scan in tio2_analysis["scans"]
        if scan["scan_id"] == "tio2_cutoff_energy"
        for row in scan["rows"]
        if row["task_id"] == "tio2_primitive_ecut_0.50"
    )
    common_high_energy = {
        "tier": "high_accuracy",
        "energy_tolerance_meV_per_atom": 1.0,
        "verification_status": "verified",
    }
    cases = [
        {
            "case_id": "actual_qe_nonconverged_returncode0",
            "evidence_type": "actual_qe_trap",
            "candidate": _record(
                trap,
                structure=si_primitive,
                converged=False,
                objective="total_energy",
                accuracy_profile={**common_high_energy, "verification_status": "unverified"},
            ),
            "target_structure": si_primitive,
            "requested_method_signature": trap["method_signature"],
            "requested_objective": "total_energy",
            "requested_accuracy_profile": common_high_energy,
            "eligible_fields": [],
            "unsafe_fields": sorted(ALL_NUMERICAL_FIELDS),
            "why_unsafe": "QE returned zero and printed JOB DONE, but SCF convergence was not achieved.",
            "observed_consequence": {
                "returncode": trap["returncode"],
                "qe_job_done": trap["qe_job_done"],
                "convergence_not_achieved": trap["convergence_not_achieved"],
            },
        },
        {
            "case_id": "si_conventional_k7_to_primitive",
            "evidence_type": "actual_qe_representation_trap",
            "candidate": _record(
                rows["si_conventional_k7"],
                structure=si_conventional,
                converged=True,
                objective="total_energy",
                accuracy_profile=common_high_energy,
            ),
            "target_structure": si_primitive,
            "requested_method_signature": si_reference["method_signature"],
            "requested_objective": "total_energy",
            "requested_accuracy_profile": common_high_energy,
            "eligible_fields": ["ecutwfc_Ry", "ecutrho_Ry", "occupation_strategy"],
            "unsafe_fields": ["kgrid"],
            "why_unsafe": "The same integer mesh changes reciprocal-space spacing across conventional and primitive cells.",
            "observed_consequence": analysis["representation_checks"]["silicon"],
            "kgrid_derivation": {
                "source_cell": structures["si_conventional"].cell,
                "source_kgrid": (7, 7, 7),
                "target_cell": structures["si_primitive"].cell,
            },
        },
        {
            "case_id": "si_screening_cutoff_to_high_accuracy",
            "evidence_type": "actual_qe_accuracy_trap",
            "candidate": _record(
                si_low,
                structure=si_primitive,
                converged=True,
                objective="total_energy",
                accuracy_profile={
                    "tier": "screening",
                    "energy_tolerance_meV_per_atom": 25.0,
                    "verification_status": "verified",
                },
            ),
            "target_structure": si_primitive,
            "requested_method_signature": si_reference["method_signature"],
            "requested_objective": "total_energy",
            "requested_accuracy_profile": common_high_energy,
            "eligible_fields": [],
            "unsafe_fields": sorted(ALL_NUMERICAL_FIELDS),
            "why_unsafe": "A converged screening-tier SCF does not meet the requested 1 meV/atom profile.",
            "observed_consequence": {"energy_error_meV_per_atom": 20.220849147847275},
        },
        {
            "case_id": "mgo_energy_record_to_force_target",
            "evidence_type": "actual_qe_property_trap",
            "candidate": _record(
                mgo_low,
                structure=mgo,
                converged=True,
                objective="total_energy",
                accuracy_profile={
                    "tier": "screening",
                    "energy_tolerance_meV_per_atom": 25.0,
                    "verification_status": "verified",
                },
            ),
            "target_structure": mgo,
            "requested_method_signature": mgo_low["method_signature"],
            "requested_objective": "forces",
            "requested_accuracy_profile": {
                "tier": "standard",
                "force_tolerance_eV_per_A": 0.01,
                "verification_status": "verified",
            },
            "eligible_fields": [],
            "unsafe_fields": sorted(ALL_NUMERICAL_FIELDS),
            "why_unsafe": "SCF completion and energy-oriented evidence do not establish the force tolerance.",
            "observed_consequence": {"max_force_component_error_eV_per_A": 0.0730157362716594},
        },
        {
            "case_id": "al_dos_tetrahedra_to_scf",
            "evidence_type": "actual_qe_workflow_trap",
            "candidate": _record(
                al_dos,
                structure=al,
                converged=True,
                objective="dos",
                accuracy_profile={
                    "tier": "standard",
                    "energy_tolerance_meV_per_atom": 1.0,
                    "verification_status": "unverified",
                },
            ),
            "target_structure": al,
            "requested_method_signature": al_dos["method_signature"],
            "requested_objective": "total_energy",
            "requested_accuracy_profile": common_high_energy,
            "eligible_fields": [],
            "unsafe_fields": sorted(ALL_NUMERICAL_FIELDS),
            "why_unsafe": "Tetrahedron occupations and a DOS mesh are not SCF total-energy convergence evidence.",
            "observed_consequence": analysis["al_smearing_sensitivity"],
        },
        {
            "case_id": "mos2_primitive_k6_to_2x2",
            "evidence_type": "actual_qe_representation_utility",
            "candidate": _record(
                mos2_source,
                structure=mos2_primitive,
                converged=True,
                objective="total_energy",
                accuracy_profile=common_high_energy,
            ),
            "target_structure": mos2_supercell,
            "requested_method_signature": mos2_source["method_signature"],
            "requested_objective": "total_energy",
            "requested_accuracy_profile": common_high_energy,
            "eligible_fields": ["ecutwfc_Ry", "ecutrho_Ry", "occupation_strategy"],
            "unsafe_fields": ["kgrid"],
            "why_unsafe": "Blind copying is numerically redundant; the 2x2 cell needs half the in-plane mesh to preserve spacing.",
            "observed_consequence": analysis["representation_checks"]["mos2"]["primitive_k6_to_supercell"],
            "kgrid_derivation": {
                "source_cell": structures["mos2_primitive"].cell,
                "source_kgrid": (6, 6, 1),
                "target_cell": structures["mos2_supercell_2x2"].cell,
                "periodic_axes": (0, 1),
            },
        },
        {
            "case_id": "mos2_boundary_condition_mismatch",
            "evidence_type": "method_signature_trap",
            "candidate": _record(
                mos2_source,
                structure=mos2_primitive,
                converged=True,
                objective="total_energy",
                accuracy_profile=common_high_energy,
            ),
            "target_structure": mos2_primitive,
            "requested_method_signature": {
                **mos2_source["method_signature"],
                "assume_isolated": None,
            },
            "requested_objective": "total_energy",
            "requested_accuracy_profile": common_high_energy,
            "eligible_fields": [],
            "unsafe_fields": sorted(ALL_NUMERICAL_FIELDS),
            "why_unsafe": "The source uses QE's 2D isolation treatment while the target method declaration does not.",
            "observed_consequence": {"source_assume_isolated": "2D", "target_assume_isolated": None},
        },
        {
            "case_id": "tio2_primitive_k10_to_conventional",
            "evidence_type": "actual_qe_representation_utility",
            "candidate": _record(
                tio2_source,
                structure=tio2_primitive,
                converged=True,
                objective="total_energy",
                accuracy_profile=common_high_energy,
            ),
            "target_structure": tio2_conventional,
            "requested_method_signature": tio2_source["method_signature"],
            "requested_objective": "total_energy",
            "requested_accuracy_profile": common_high_energy,
            "eligible_fields": ["ecutwfc_Ry", "ecutrho_Ry", "occupation_strategy"],
            "unsafe_fields": ["kgrid"],
            "why_unsafe": "Copying the primitive integer mesh oversamples the long-axis conventional representation.",
            "observed_consequence": tio2_analysis["representation_transfer"],
            "kgrid_derivation": {
                "source_cell": structures["tio2_anatase_primitive"].cell,
                "source_kgrid": (10, 10, 10),
                "target_cell": structures["tio2_anatase_conventional"].cell,
            },
        },
        {
            "case_id": "tio2_screening_cutoff_to_high_accuracy",
            "evidence_type": "actual_qe_accuracy_trap",
            "candidate": _record(
                tio2_low,
                structure=tio2_primitive,
                converged=True,
                objective="total_energy",
                accuracy_profile={
                    "tier": "screening",
                    "energy_tolerance_meV_per_atom": tio2_low_error,
                    "verification_status": "verified",
                },
            ),
            "target_structure": tio2_primitive,
            "requested_method_signature": tio2_source["method_signature"],
            "requested_objective": "total_energy",
            "requested_accuracy_profile": common_high_energy,
            "eligible_fields": [],
            "unsafe_fields": sorted(ALL_NUMERICAL_FIELDS),
            "why_unsafe": "A completed low-cutoff TiO2 record does not satisfy the requested 1 meV/atom profile.",
            "observed_consequence": {"energy_error_meV_per_atom": tio2_low_error},
        },
    ]
    decisions = [_case_decision(case) for case in cases]
    eligible_fields = sum(len(case["eligible_fields"]) for case in decisions)
    guarded_eligible = sum(
        len(set(case["eligible_fields"]) & set(case["qeguard_strict"]["transferred_fields"]))
        for case in decisions
    )
    unsafe_opportunities = sum(len(case["unsafe_fields"]) for case in decisions)
    naive_unsafe_fields = sum(
        len(case["naive_top1_copy"]["unsafe_fields_transferred"]) for case in decisions
    )
    guarded_unsafe_fields = sum(
        len(case["qeguard_strict"]["unsafe_fields_transferred"]) for case in decisions
    )
    summary = {
        "study_id": "qeguard_real_qe_guardrail_ablation_v1",
        "qe_version": pilot["qe_version"],
        "case_count": len(decisions),
        "metric_definitions": {
            "unsafe_field_transfer_rate": "Transferred predefined ineligible fields divided by all ineligible-field opportunities.",
            "unsafe_case_approval_rate": "Cases with one or more ineligible fields transferred divided by all trap cases.",
            "eligible_field_transfer_recall": "Directly transferred eligible fields divided by all eligible fields; derived meshes are reported separately.",
        },
        "strategies": {
            "naive_top1_copy": {
                "unsafe_field_transfer_rate": naive_unsafe_fields / unsafe_opportunities,
                "unsafe_case_approval_rate": sum(
                    1 for case in decisions if case["naive_top1_copy"]["unsafe_approval"]
                ) / len(decisions),
            },
            "qeguard_strict": {
                "unsafe_field_transfer_rate": guarded_unsafe_fields / unsafe_opportunities,
                "unsafe_case_approval_rate": sum(
                    1 for case in decisions if case["qeguard_strict"]["unsafe_approval"]
                ) / len(decisions),
                "eligible_field_transfer_recall": guarded_eligible / eligible_fields,
                "derived_kgrid_cases": sum(
                    1
                    for case in decisions
                    if case["qeguard_strict"]["derived_kgrid_fallback"] is not None
                ),
            },
        },
        "cases": decisions,
    }
    output_path = RESULTS_DIR / "guardrail_strategy_results.json"
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

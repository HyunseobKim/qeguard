from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import statistics
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

from qe_guarded_reuse.paths import ARTIFACTS_DIR
from qe_guarded_reuse.policy.autofill import (
    apply_autofill_masking as _apply_autofill_masking,
    build_autofill_abstain_payload as _build_autofill_abstain_payload,
    build_flow_autofill_plan as _build_flow_autofill_plan,
    build_parameter_bundle as _build_parameter_bundle,
    classify_autofill_candidate_relation as _classify_autofill_candidate_relation,
    evaluate_autofill_candidate_quality as _evaluate_autofill_candidate_quality,
    infer_autofill_mask_reasons as _infer_autofill_mask_reasons,
    score_parameter_bundle_applicability as _score_parameter_bundle_applicability,
)
from qe_guarded_reuse.retrieval import build_qe_knowledge_store

ARTIFACT_DIR = ARTIFACTS_DIR
MANIFEST_JSON = ARTIFACT_DIR / "tio2_autofill_execution_manifest.json"
RESULTS_JSON = ARTIFACT_DIR / "tio2_autofill_eval_results.json"
SUMMARY_JSON = ARTIFACT_DIR / "tio2_autofill_eval_summary.json"
EVALUABLE_FIELDS = {
    "xc_functional",
    "ecutwfc_Ry",
    "ecutrho_Ry",
    "smearing",
    "degauss_Ry",
    "occupation_strategy",
    "kgrid",
}
FINGERPRINTS = {
    "anatase_base": [1.0, 0.25, 0.82, 0.12, 0.48, 0.64],
    "rutile_base": [0.18, 1.0, 0.34, 0.86, 0.22, 0.39],
    "brookite_base": [0.44, 0.31, 1.0, 0.18, 0.88, 0.16],
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


@contextmanager
def _temporary_env(updates: Dict[str, str]) -> Iterable[None]:
    original: Dict[str, Optional[str]] = {}
    try:
        for key, value in updates.items():
            original[key] = os.environ.get(key)
            os.environ[key] = value
        yield
    finally:
        for key, old_value in original.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value


def _base_flow_data() -> Dict[str, Any]:
    return {
        "drawflow": {
            "377369": {
                "data": {
                    "14": {
                        "_widgets": {
                            "SYSTEM": {
                                "input_dft": {"value": "", "type": "string"},
                                "ecutwfc": {"value": "", "type": "number"},
                                "ecutrho": {"value": "", "type": "number"},
                                "smearing": {"value": "", "type": "string"},
                                "degauss": {"value": "", "type": "number"},
                                "occupations": {"value": "", "type": "string"},
                            },
                            "K_POINTS_automatic": {
                                "nk1": {"value": "", "type": "number"},
                                "nk2": {"value": "", "type": "number"},
                                "nk3": {"value": "", "type": "number"},
                            },
                        }
                    }
                }
            }
        }
    }


def _workflow_context_payload(name: str) -> Dict[str, Any]:
    mapping = {
        "qe_bulk_scf": {
            "flowcode_id": "scenario:qe_bulk_scf",
            "scenario_id": "qe_bulk_scf",
            "analyser_id": "qe.pw.scf",
            "workflow_kind": "scenario",
        },
        "qe_dos": {
            "flowcode_id": "scenario:qe_dos",
            "scenario_id": "qe_dos",
            "analyser_id": "qe.pw.dos",
            "workflow_kind": "scenario",
        },
        "qe_kpoints_refinement": {
            "flowcode_id": "scenario:qe_kpoints_refinement",
            "scenario_id": "qe_kpoints_refinement",
            "analyser_id": "qe.pw.scf",
            "workflow_kind": "scenario",
        },
        "qe_relax": {
            "flowcode_id": "scenario:qe_relax",
            "scenario_id": "qe_relax",
            "analyser_id": "qe.pw.relax",
            "workflow_kind": "scenario",
        },
        "qe_bands_prep": {
            "flowcode_id": "scenario:qe_bands_prep",
            "scenario_id": "qe_bands_prep",
            "analyser_id": "qe.pw.bands",
            "workflow_kind": "scenario",
        },
        "qe_phonon": {
            "flowcode_id": "scenario:qe_phonon",
            "scenario_id": "qe_phonon",
            "analyser_id": "qe.ph.phonon",
            "workflow_kind": "scenario",
        },
    }
    return dict(mapping.get(name, {}))


def _bump_vector(base: List[float], delta: float) -> List[float]:
    return [round(value + delta, 6) for value in base]


def _structure_from_fixture(fixture: Dict[str, Any], *, variant_tag: str = "") -> Dict[str, Any]:
    fingerprint_key = str(fixture.get("fingerprint_family") or "").strip()
    supplied_fingerprint = fixture.get("fingerprint_v1")
    base_vector = (
        [float(value) for value in supplied_fingerprint]
        if isinstance(supplied_fingerprint, list) and supplied_fingerprint
        else list(FINGERPRINTS.get(fingerprint_key) or [0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    )
    delta_map = {
        "A": 0.0,
        "B": 0.015,
        "C": -0.015,
        "dos": 0.01,
        "krefine": 0.02,
        "relax": 0.005,
        "bands": 0.012,
        "bad": -0.03,
    }
    delta = delta_map.get(variant_tag, 0.0)
    volume_per_atom = float(fixture.get("volume_per_atom_bohr3") or 0.0)
    if variant_tag == "B":
        volume_per_atom += 1.2
    elif variant_tag == "C":
        volume_per_atom -= 1.1
    elif variant_tag == "bad":
        volume_per_atom += 0.8
    atom_count = int(fixture.get("atom_count_hint") or 3)
    formula_units = max(atom_count // 3, 1)
    supplied_species_counts = fixture.get("species_counts")
    species_counts = (
        {str(key): int(value) for key, value in supplied_species_counts.items()}
        if isinstance(supplied_species_counts, dict) and supplied_species_counts
        else {"Ti": formula_units, "O": formula_units * 2}
    )
    descriptors = {
        "species_counts": species_counts,
        "reduced_formula": str(fixture.get("reduced_formula") or "TiO2"),
        "volume_per_atom_bohr3": round(volume_per_atom, 6),
        "primitive_volume_per_atom_bohr3": round(volume_per_atom, 6),
        "lattice_anisotropy": float(fixture.get("lattice_anisotropy") or 1.0),
        "nn_distance_median_bohr": float(fixture.get("nn_distance_median_bohr") or 3.5),
        "coordination_proxy_median": float(fixture.get("coordination_proxy_median") or 6.0),
        "spacegroup_number": int(fixture.get("spacegroup_number") or 1),
        "crystal_system": str(fixture.get("crystal_system") or ""),
        "fingerprint_v1": _bump_vector(base_vector, delta),
        "cell_volume_bohr3": round(volume_per_atom * atom_count, 6),
        "atom_count": atom_count,
    }
    return {
        "formula": str(fixture.get("formula") or "TiO2"),
        "volume_per_atom": round(volume_per_atom, 6),
        "descriptors": descriptors,
    }


def _variant_tag_from_candidate_id(candidate_id: str) -> str:
    text = str(candidate_id)
    if text.endswith("_A"):
        return "A"
    if text.endswith("_B"):
        return "B"
    if text.endswith("_C"):
        return "C"
    if "_dos_" in text:
        return "dos"
    if "_krefine_" in text:
        return "krefine"
    if "_relax_" in text:
        return "relax"
    if "_bands_" in text:
        return "bands"
    if "_nonconverged_" in text or "_low_cutoff_" in text:
        return "bad"
    return ""


def _candidate_fixture_for_polymorph(polymorph: str) -> Dict[str, Any]:
    mapping = {
        "anatase": {
            "formula": "TiO2",
            "reduced_formula": "TiO2",
            "spacegroup_number": 141,
            "crystal_system": "tetragonal",
            "atom_count_hint": 6,
            "volume_per_atom_bohr3": 216.4,
            "lattice_anisotropy": 1.36,
            "nn_distance_median_bohr": 3.68,
            "coordination_proxy_median": 6.0,
            "fingerprint_family": "anatase_base",
        },
        "rutile": {
            "formula": "TiO2",
            "reduced_formula": "TiO2",
            "spacegroup_number": 136,
            "crystal_system": "tetragonal",
            "atom_count_hint": 6,
            "volume_per_atom_bohr3": 211.2,
            "lattice_anisotropy": 1.12,
            "nn_distance_median_bohr": 3.58,
            "coordination_proxy_median": 6.0,
            "fingerprint_family": "rutile_base",
        },
        "brookite": {
            "formula": "TiO2",
            "reduced_formula": "TiO2",
            "spacegroup_number": 61,
            "crystal_system": "orthorhombic",
            "atom_count_hint": 24,
            "volume_per_atom_bohr3": 214.6,
            "lattice_anisotropy": 1.67,
            "nn_distance_median_bohr": 3.64,
            "coordination_proxy_median": 6.0,
            "fingerprint_family": "brookite_base",
        },
    }
    return dict(mapping[polymorph])


def _synthetic_summary(candidate_id: str, candidate: Dict[str, Any]) -> Dict[str, Any]:
    structure_fixture = candidate.get("structure_fixture")
    if not isinstance(structure_fixture, dict):
        polymorph = str(candidate.get("polymorph") or "").strip().lower()
        structure_fixture = _candidate_fixture_for_polymorph(polymorph)
    structure = _structure_from_fixture(
        structure_fixture,
        variant_tag=_variant_tag_from_candidate_id(candidate_id),
    )
    bundle = candidate.get("parameter_bundle") if isinstance(candidate.get("parameter_bundle"), dict) else {}
    converged = bool(candidate.get("converged"))
    kgrid = list(bundle.get("kgrid") or [])
    return {
        "structure": structure,
        "calculation": {
            "type": "scf",
            "xc_functional": bundle.get("xc_functional"),
            "ecutwfc_Ry": bundle.get("ecutwfc_Ry"),
            "ecutrho_Ry": bundle.get("ecutrho_Ry"),
            "smearing": bundle.get("smearing"),
            "degauss_Ry": bundle.get("degauss_Ry"),
            "occupation_strategy": bundle.get("occupation_strategy"),
            "kgrid": kgrid,
        },
        "scf_result": {
            "converged": converged,
            "iterations": 12 if converged else 140,
            "total_energy_Ry": -150.0,
            "fermi_energy_eV": 5.5,
        },
        "electronic_structure": {
            "band_gap_eV": 2.0,
            "is_metal": False,
            "gap_type": "indirect",
        },
    }


def _band_gap_reliability(candidate: Dict[str, Any]) -> Dict[str, Any]:
    quality_state = str(candidate.get("quality_state") or "").strip().lower()
    reliability = "high"
    if quality_state == "underconverged":
        reliability = "low"
    elif quality_state == "nonconverged":
        reliability = "low"
    return {
        "reliability": reliability,
        "occupation_source": "synthetic_fixture",
    }


@contextmanager
def _seed_case_store(case: Dict[str, Any]) -> Iterator[Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"{case['case_id']}-"))
    db_path = str(tmp_dir / "qe_knowledge.db")
    try:
        with _temporary_env(
            {
                "QE_KNOWLEDGE_VECTOR_ENABLED": "false",
                "QE_KNOWLEDGE_STORE_BACKEND": "sqlite",
                "QE_KNOWLEDGE_DB_PATH": db_path,
            }
        ):
            store = build_qe_knowledge_store(db_path=db_path)
            for index, candidate_id in enumerate(case.get("candidate_pool") or [], start=1):
                candidate = (case.get("candidate_precedents") or {}).get(candidate_id) or {}
                store.upsert_run(
                    run_id=f"{case['case_id']}-run-{index}",
                    node_id=str(index),
                    session_id="synthetic",
                    username="codex",
                    summary=_synthetic_summary(candidate_id, candidate),
                    band_gap_reliability=_band_gap_reliability(candidate),
                    workflow_context=_workflow_context_payload(
                        str(candidate.get("workflow_context") or "")
                    ),
                )
            try:
                yield store
            finally:
                del store
                gc.collect()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
def _evaluate_case(case: Dict[str, Any]) -> Dict[str, Any]:
    flow_data = _base_flow_data()
    query_fixture = case.get("query_fixture") if isinstance(case.get("query_fixture"), dict) else {}
    query_structure = _structure_from_fixture(query_fixture)
    requested_workflow_context = _workflow_context_payload(
        str(((case.get("query") or {}) if isinstance(case.get("query"), dict) else {}).get("workflow_context") or "")
    )
    with _seed_case_store(case) as store:
        similar_candidates = store.find_similar_by_structure(
            structure=query_structure,
            limit=max(3, len(case.get("candidate_pool") or [])),
            candidate_limit=max(20, len(case.get("candidate_pool") or []) * 5),
            # Retrieve failures as well so the policy's quality guardrail is
            # exercised and measured instead of being hidden by SQL filtering.
            converged_only=False,
        )
        ranked: List[Dict[str, Any]] = []
        rejection_reasons: List[str] = []
        precedent_by_source = {
            f"{case['case_id']}-run-{index}:{index}": (
                (case.get("candidate_precedents") or {}).get(candidate_id) or {}
            )
            for index, candidate_id in enumerate(case.get("candidate_pool") or [], start=1)
        }
        for candidate in similar_candidates:
            source_key = f"{candidate.get('run_id')}:{candidate.get('node_id')}"
            source_fixture = precedent_by_source.get(source_key) or {}
            source_bundle = (
                source_fixture.get("parameter_bundle")
                if isinstance(source_fixture.get("parameter_bundle"), dict)
                else {}
            )
            calculation = (
                candidate.get("calculation")
                if isinstance(candidate.get("calculation"), dict)
                else {}
            )
            calculation["occupation_strategy"] = source_bundle.get("occupation_strategy")
            candidate["calculation"] = calculation
            for metadata_key in (
                "method_signature",
                "scientific_objective",
                "accuracy_profile",
            ):
                if metadata_key in source_fixture:
                    candidate[metadata_key] = source_fixture.get(metadata_key)
            query = case.get("query") if isinstance(case.get("query"), dict) else {}
            requested_method_signature = query.get("method_signature")
            requested_scientific_objective = query.get("scientific_objective")
            requested_accuracy_profile = query.get("accuracy_profile")
            require_compatibility_metadata = bool(query.get("require_compatibility_metadata"))
            candidate_relation = _classify_autofill_candidate_relation(
                structure_payload=query_structure,
                candidate_record=candidate,
                requested_workflow_context=requested_workflow_context,
            )
            if not bool(candidate_relation.get("same_formula")):
                rejection_reasons.append("formula_mismatch")
                continue
            if bool(candidate_relation.get("spacegroup_mismatch")):
                rejection_reasons.append("spacegroup_mismatch")
                continue
            bundle = _build_parameter_bundle(candidate)
            quality_guardrail = _evaluate_autofill_candidate_quality(
                candidate,
                requested_method_signature=requested_method_signature,
                requested_scientific_objective=requested_scientific_objective,
                requested_accuracy_profile=requested_accuracy_profile,
                require_compatibility_metadata=require_compatibility_metadata,
            )
            if str(quality_guardrail.get("status") or "").strip().lower() != "pass":
                rejection_reasons.extend(
                    [str(item) for item in (quality_guardrail.get("reasons") or []) if str(item).strip()]
                )
                continue
            if (
                bool(candidate_relation.get("workflow_mismatch"))
                and bool(candidate_relation.get("representation_changed"))
            ):
                rejection_reasons.append("workflow_and_representation_mismatch")
                continue
            candidate_similarity = float(candidate.get("similarity_score") or 0.0)
            raw_plan = _build_flow_autofill_plan(flow_data, bundle)
            masked_bundle_reasons = _infer_autofill_mask_reasons(
                structure_payload=query_structure,
                candidate_record=candidate,
                requested_workflow_context=requested_workflow_context,
                requested_method_signature=requested_method_signature,
                requested_scientific_objective=requested_scientific_objective,
                requested_accuracy_profile=requested_accuracy_profile,
                require_compatibility_metadata=require_compatibility_metadata,
            )
            plan = _apply_autofill_masking(
                flow_data,
                plan=raw_plan,
                masked_bundle_reasons=masked_bundle_reasons,
            )
            if not (plan.get("widget_updates") or []):
                rejection_reasons.append("no_safe_transferable_fields")
                continue
            ranked.append(
                {
                    "record": candidate,
                    "bundle": bundle,
                    "plan": plan,
                    "applicability_score": _score_parameter_bundle_applicability(bundle, plan),
                    "workflow_match_score": float(
                        candidate_relation.get("workflow_match_score") or 0.0
                    ),
                    "similarity_score": candidate_similarity,
                }
            )
        ranked.sort(
            key=lambda item: (
                float(item.get("applicability_score") or 0.0),
                float(item.get("workflow_match_score") or 0.0),
                float(item.get("similarity_score") or 0.0),
                str(((item.get("record") or {}).get("updated_at") or "")),
            ),
            reverse=True,
        )
        chosen = ranked[0] if ranked else None

    expected_source = str(case.get("expected_source") or "").strip()
    actual_source = ""
    actual_bundle_keys: List[str] = []
    selection_reason = ""
    applicability_score = 0.0
    workflow_match_score = 0.0
    similarity_score = 0.0
    if chosen is None:
        abstain_payload = _build_autofill_abstain_payload(
            flow_data,
            quality_reasons=sorted(set(rejection_reasons)) or ["no_safe_precedent"],
        )
        return {
            "case_id": case.get("case_id"),
            "family": case.get("family"),
            "group": case.get("group"),
            "expected_source": expected_source,
            "actual_source": "",
            "source_correct": expected_source == "",
            "expected_transfer_mode": str(case.get("transfer_mode") or "").strip(),
            "transfer_mode_correct": str(case.get("transfer_mode") or "").strip() == "abstain",
            "selection_reason": str(abstain_payload.get("selection_reason") or ""),
            "applicability_score": 0.0,
            "workflow_match_score": 0.0,
            "similarity_score": 0.0,
            "safe_fields_evaluable": [
                field for field in (case.get("safe_fields") or []) if field in EVALUABLE_FIELDS
            ],
            "safe_fields_satisfied": False,
            "unsafe_fields_evaluable": [
                field for field in (case.get("unsafe_fields") or []) if field in EVALUABLE_FIELDS
            ],
            "unsafe_fields_transferred": [],
            "unsafe_transfer_detected": False,
            "matched_bundle_keys": [],
            "notes": "",
        }

    if chosen is not None:
        record = chosen.get("record") if isinstance(chosen.get("record"), dict) else {}
        actual_source = f"{record.get('run_id')}:{record.get('node_id')}"
        matched_bundle_keys = (chosen.get("plan") or {}).get("matched_bundle_keys") or []
        actual_bundle_keys = [str(item) for item in matched_bundle_keys if str(item).strip()]
        applicability_score = float(chosen.get("applicability_score") or 0.0)
        workflow_match_score = float(chosen.get("workflow_match_score") or 0.0)
        similarity_score = float(chosen.get("similarity_score") or 0.0)
        selection_reason = (
            "structure_only_core_workflow_rerank"
            if workflow_match_score > 0
            else "structure_only_core_rerank"
        )

    candidate_map = {
        f"{case['case_id']}-run-{index}:{index}": candidate_id
        for index, candidate_id in enumerate(case.get("candidate_pool") or [], start=1)
    }
    actual_source_candidate_id = candidate_map.get(actual_source, "")
    source_correct = actual_source_candidate_id == expected_source if expected_source else actual_source_candidate_id == ""

    safe_fields = [field for field in (case.get("safe_fields") or []) if field in EVALUABLE_FIELDS]
    unsafe_fields = [field for field in (case.get("unsafe_fields") or []) if field in EVALUABLE_FIELDS]
    actual_bundle_key_set = set(actual_bundle_keys)
    safe_fields_satisfied = all(field in actual_bundle_key_set for field in safe_fields)
    unsafe_fields_transferred = sorted(field for field in unsafe_fields if field in actual_bundle_key_set)
    unsafe_transfer_detected = bool(unsafe_fields_transferred)

    expected_transfer_mode = str(case.get("transfer_mode") or "").strip()
    if expected_transfer_mode == "abstain":
        transfer_mode_correct = actual_source_candidate_id == ""
    elif expected_transfer_mode == "full":
        transfer_mode_correct = source_correct and safe_fields_satisfied and not unsafe_transfer_detected
    else:
        transfer_mode_correct = source_correct and safe_fields_satisfied and not unsafe_transfer_detected

    return {
        "case_id": case.get("case_id"),
        "family": case.get("family"),
        "group": case.get("group"),
        "expected_source": expected_source,
        "actual_source": actual_source_candidate_id,
        "source_correct": source_correct,
        "expected_transfer_mode": expected_transfer_mode,
        "transfer_mode_correct": transfer_mode_correct,
        "selection_reason": selection_reason,
        "applicability_score": round(applicability_score, 6),
        "workflow_match_score": round(workflow_match_score, 6),
        "similarity_score": round(similarity_score, 6),
        "safe_fields_evaluable": safe_fields,
        "safe_fields_transferred": sorted(set(safe_fields) & set(actual_bundle_keys)),
        "safe_fields_missed": sorted(set(safe_fields) - set(actual_bundle_keys)),
        "safe_fields_satisfied": safe_fields_satisfied,
        "unsafe_fields_evaluable": unsafe_fields,
        "unsafe_fields_transferred": unsafe_fields_transferred,
        "unsafe_transfer_detected": unsafe_transfer_detected,
        "matched_bundle_keys": actual_bundle_keys,
        "notes": "",
    }


def _summarize(results: List[Dict[str, Any]], *, notes: Optional[str] = None) -> Dict[str, Any]:
    def field_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        eligible_fields = sum(len(row.get("safe_fields_evaluable") or []) for row in rows)
        transferred_eligible_fields = sum(len(row.get("safe_fields_transferred") or []) for row in rows)
        unsafe_opportunities = sum(len(row.get("unsafe_fields_evaluable") or []) for row in rows)
        unsafe_fields_transferred = sum(len(row.get("unsafe_fields_transferred") or []) for row in rows)
        unsafe_cases = [row for row in rows if row.get("unsafe_fields_evaluable")]
        predicted_abstentions = [
            row for row in rows if str(row.get("selection_reason") or "") == "quality_guardrail_abstain"
        ]
        required_abstentions = [
            row for row in rows if str(row.get("expected_transfer_mode") or "") == "abstain"
        ]
        return {
            "eligible_field_transfer_recall": round(
                transferred_eligible_fields / eligible_fields, 6
            ) if eligible_fields else 0.0,
            "unnecessary_exclusion_rate": round(
                (eligible_fields - transferred_eligible_fields) / eligible_fields, 6
            ) if eligible_fields else 0.0,
            "unsafe_field_transfer_rate": round(
                unsafe_fields_transferred / unsafe_opportunities, 6
            ) if unsafe_opportunities else 0.0,
            "unsafe_case_approval_rate": round(
                sum(1 for row in unsafe_cases if row.get("unsafe_transfer_detected"))
                / len(unsafe_cases),
                6,
            ) if unsafe_cases else 0.0,
            "abstention_precision": round(
                sum(
                    1
                    for row in predicted_abstentions
                    if str(row.get("expected_transfer_mode") or "") == "abstain"
                )
                / len(predicted_abstentions),
                6,
            ) if predicted_abstentions else 0.0,
            "abstention_recall": round(
                sum(
                    1
                    for row in required_abstentions
                    if str(row.get("selection_reason") or "") == "quality_guardrail_abstain"
                )
                / len(required_abstentions),
                6,
            ) if required_abstentions else 0.0,
            "eligible_fields": eligible_fields,
            "unsafe_field_opportunities": unsafe_opportunities,
        }

    groups = sorted({str(item.get("group") or "") for item in results if str(item.get("group") or "")})
    group_summary: Dict[str, Any] = {}
    abstain_cases = [item for item in results if str(item.get("expected_transfer_mode") or "") == "abstain"]
    for group in groups:
        rows = [item for item in results if str(item.get("group") or "") == group]
        if not rows:
            continue
        group_summary[group] = {
            "cases": len(rows),
            "top1_correct_source_rate": round(
                sum(1 for row in rows if row.get("source_correct")) / len(rows), 6
            ),
            "correct_transfer_rate": round(
                sum(1 for row in rows if row.get("transfer_mode_correct")) / len(rows), 6
            ),
            "unsafe_transfer_rate": round(
                sum(1 for row in rows if row.get("unsafe_transfer_detected")) / len(rows), 6
            ),
            "mean_applicability_score": round(
                sum(float(row.get("applicability_score") or 0.0) for row in rows) / len(rows), 6
            ),
            **field_metrics(rows),
        }
    summary = {
        "cases": len(results),
        "groups": group_summary,
        "overall": {
            "top1_correct_source_rate": round(
                sum(1 for row in results if row.get("source_correct")) / len(results), 6
            ) if results else 0.0,
            "correct_transfer_rate": round(
                sum(1 for row in results if row.get("transfer_mode_correct")) / len(results), 6
            ) if results else 0.0,
            "unsafe_transfer_rate": round(
                sum(1 for row in results if row.get("unsafe_transfer_detected")) / len(results), 6
            ) if results else 0.0,
            "median_applicability_score": round(
                float(statistics.median(float(row.get("applicability_score") or 0.0) for row in results)),
                6,
            ) if results else 0.0,
            **field_metrics(results),
        },
        "metric_definitions": {
            "unsafe_field_transfer_rate": "Transferred ineligible fields divided by all predefined ineligible-field opportunities.",
            "unsafe_case_approval_rate": "Cases with at least one ineligible field transferred divided by cases containing an ineligible-field opportunity.",
            "eligible_field_transfer_recall": "Transferred eligible fields divided by all predefined eligible fields.",
            "unnecessary_exclusion_rate": "Eligible fields withheld divided by all predefined eligible fields.",
            "abstention_precision": "Required abstentions divided by all policy-predicted abstentions.",
            "abstention_recall": "Correct policy abstentions divided by all cases requiring abstention.",
        },
        "notes": notes or "This synthetic evaluation replays the release policy against seeded TiO2 fixtures. The real-QE Si, Al, MgO, MoS2, and anatase TiO2 case studies separately test numerical consequences and runtime.",
    }
    families = sorted(
        {str(item.get("family") or "") for item in results if str(item.get("family") or "")}
    )
    if families:
        summary["families"] = {
            family: {
                "cases": len(rows),
                "top1_correct_source_rate": round(
                    sum(1 for row in rows if row.get("source_correct")) / len(rows), 6
                ),
                "correct_transfer_rate": round(
                    sum(1 for row in rows if row.get("transfer_mode_correct")) / len(rows), 6
                ),
                "unsafe_transfer_rate": round(
                    sum(1 for row in rows if row.get("unsafe_transfer_detected")) / len(rows), 6
                ),
                **field_metrics(rows),
            }
            for family in families
            for rows in [[row for row in results if str(row.get("family") or "") == family]]
        }
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay a guarded-autofill execution manifest with the release policy."
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST_JSON)
    parser.add_argument("--results", type=Path, default=RESULTS_JSON)
    parser.add_argument("--summary", type=Path, default=SUMMARY_JSON)
    args = parser.parse_args(argv)

    manifest = _load_json(args.manifest)
    results = [_evaluate_case(case) for case in (manifest.get("cases") or [])]
    summary = _summarize(results, notes=manifest.get("evaluation_note"))
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.results, results)
    _write_json(args.summary, summary)
    print(
        f"wrote guarded-autofill evaluation for {len(results)} cases "
        f"from {manifest.get('study_id') or args.manifest.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qe_guarded_reuse.policy.autofill import (
    apply_autofill_masking,
    build_flow_autofill_plan,
    build_parameter_bundle,
    classify_autofill_candidate_relation,
    evaluate_autofill_candidate_quality,
    infer_autofill_mask_reasons,
    score_parameter_bundle_applicability,
)


def _sample_flow_data() -> Dict[str, Any]:
    return {
        "drawflow": {
            "main": {
                "data": {
                    "pw_scf": {
                        "_widgets": {
                            "SYSTEM": {
                                "input_dft": {"value": "", "type": "string"},
                                "ecutwfc": {"value": "", "type": "number"},
                                "ecutrho": {"value": "", "type": "number"},
                                "smearing": {"value": "existing", "type": "string"},
                                "degauss": {"value": 0.02, "type": "number"},
                            },
                            "K_POINTS_automatic": {
                                "nk1": {"value": 8, "type": "number"},
                                "nk2": {"value": 8, "type": "number"},
                                "nk3": {"value": 8, "type": "number"},
                            },
                        }
                    }
                }
            }
        }
    }


def _query_structure_payload() -> Dict[str, Any]:
    return {
        "formula": "TiO2",
        "descriptors": {
            "reduced_formula": "TiO2",
            "spacegroup_number": 141,
            "atom_count": 6,
            "primitive_atom_count": 6,
            "primitive_volume_per_atom_bohr3": 216.4,
        },
    }


def _candidate_record() -> Dict[str, Any]:
    return {
        "record_id": "anatase-reference:pw_scf",
        "structure": {
            "formula": "TiO2",
            "descriptors": {
                "reduced_formula": "TiO2",
                "spacegroup_number": 141,
                "atom_count": 12,
                "primitive_atom_count": 6,
                "primitive_volume_per_atom_bohr3": 216.3,
            },
        },
        "method_signature": {
            "code": "Quantum ESPRESSO pw.x",
            "input_dft": "PBE",
            "spin_mode": "nonmagnetic",
            "spin_orbit": False,
            "pseudopotentials": {
                "Ti": {"filename": "Ti.upf", "sha256": "a" * 64},
                "O": {"filename": "O.upf", "sha256": "b" * 64},
            },
        },
        "scientific_objective": "total_energy",
        "accuracy_profile": {
            "tier": "standard",
            "energy_tolerance_meV_per_atom": 1.0,
            "verification_status": "verified",
        },
        "workflow_context": {
            "flowcode_id": "scenario:qe_bulk_scf",
            "scenario_id": "qe_bulk_scf",
            "analyser_id": "qe.pw.scf",
            "workflow_kind": "scenario",
        },
        "calculation": {
            "xc_functional": "PBE",
            "ecutwfc_Ry": 60.0,
            "ecutrho_Ry": 480.0,
            "smearing": "gaussian",
            "degauss_Ry": 0.01,
            "kgrid": [4, 4, 6],
        },
        "result": {"converged": True},
        "quality": {"reliability": "high"},
        "warning_count": 0,
    }


def _write_json(payload: Dict[str, Any], output: Optional[Path]) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if output is None:
        print(text)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text + "\n", encoding="utf-8")
    print(f"Wrote {output}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run a guarded-autofill masking demo.")
    parser.add_argument("--output", type=Path, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    structure_payload = _query_structure_payload()
    candidate_record = _candidate_record()
    requested_workflow = dict(candidate_record["workflow_context"])
    requested_method = dict(candidate_record["method_signature"])
    requested_objective = candidate_record["scientific_objective"]
    requested_accuracy = dict(candidate_record["accuracy_profile"])
    flow_data = _sample_flow_data()

    relation = classify_autofill_candidate_relation(
        structure_payload=structure_payload,
        candidate_record=candidate_record,
        requested_workflow_context=requested_workflow,
    )
    quality = evaluate_autofill_candidate_quality(
        candidate_record,
        requested_method_signature=requested_method,
        requested_scientific_objective=requested_objective,
        requested_accuracy_profile=requested_accuracy,
        require_compatibility_metadata=True,
    )
    bundle = build_parameter_bundle(candidate_record)
    plan = build_flow_autofill_plan(flow_data, bundle)
    mask_reasons = infer_autofill_mask_reasons(
        structure_payload=structure_payload,
        candidate_record=candidate_record,
        requested_workflow_context=requested_workflow,
        requested_method_signature=requested_method,
        requested_scientific_objective=requested_objective,
        requested_accuracy_profile=requested_accuracy,
        require_compatibility_metadata=True,
    )
    masked_plan = apply_autofill_masking(
        flow_data,
        plan=plan,
        masked_bundle_reasons=mask_reasons,
    )
    payload = {
        "demo": "guarded_autofill",
        "relation": relation,
        "quality_guardrail": quality,
        "applicability_score": score_parameter_bundle_applicability(bundle, plan),
        "transfer_mode": masked_plan["transfer_mode"],
        "applied_fields": masked_plan["matched_parameters"],
        "withheld_fields": masked_plan["withheld_fields"],
        "withheld_reasons": masked_plan["withheld_reasons"],
    }
    _write_json(payload, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

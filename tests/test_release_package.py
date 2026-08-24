from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from qe_guarded_reuse.paths import (
    ARTIFACTS_DIR,
    BENCHMARK_DIR,
    BENCHMARK_DATA_DIR,
    QE_CASE_STUDY_ARTIFACTS_DIR,
    RELEASE_ROOT,
)
from qe_guarded_reuse.policy.autofill import (
    apply_autofill_masking,
    build_flow_autofill_plan,
    build_parameter_bundle,
    classify_autofill_candidate_relation,
    derive_kgrid_from_reciprocal_spacing,
    evaluate_autofill_candidate_quality,
    evaluate_accuracy_compatibility,
    evaluate_method_compatibility,
    evaluate_objective_compatibility,
    infer_autofill_mask_reasons,
)


GENERATED_HEADLINE_PATHS = (
    BENCHMARK_DIR / "public_mini_polymorph_v2_candidate_617f.independent_results.json",
    BENCHMARK_DIR / "public_mini_polymorph_v2_candidate_617f.independent_symmetry_probe.json",
    BENCHMARK_DIR / "public_mini_polymorph_v2_candidate_617f.structurematcher_formula_gated.json",
    BENCHMARK_DIR
    / "public_mini_polymorph_v2_candidate_617f.soap_cosine_stronger_n6_l6_s03_formula_gated.json",
    BENCHMARK_DIR
    / "public_mini_polymorph_v2_candidate_617f.independent_grid_symmetry_volume_sensitivity.json",
    BENCHMARK_DIR
    / "public_mini_polymorph_v2_candidate_617f.independent_volume_fingerprint_swap_sensitivity.json",
    BENCHMARK_DIR
    / "public_mini_polymorph_v2_candidate_617f.independent_input_invariance.json",
    BENCHMARK_DIR / "public_mini_polymorph_v2_candidate_617f.core_results.json",
    ARTIFACTS_DIR / "tio2_autofill_eval_summary.json",
    ARTIFACTS_DIR / "polymorph_family_breadth_eval_summary.json",
    ARTIFACTS_DIR / "polymorph_family_breadth_execution_manifest.json",
    QE_CASE_STUDY_ARTIFACTS_DIR / "headline_summary.json",
)


def _module_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(RELEASE_ROOT / "src")
    return env


def test_package_imports_smoke() -> None:
    import qe_guarded_reuse
    import qe_guarded_reuse.cli.qe_knowledge_benchmark
    import qe_guarded_reuse.parsing
    import qe_guarded_reuse.policy
    import qe_guarded_reuse.retrieval

    assert qe_guarded_reuse.RELEASE_ROOT == RELEASE_ROOT


def test_cli_synthetic_benchmark_runs(tmp_path: Path) -> None:
    output_json = tmp_path / "benchmark.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "qe_guarded_reuse.cli.qe_knowledge_benchmark",
            "--output",
            str(output_json),
            "--top-k",
            "1,3",
        ],
        cwd=str(RELEASE_ROOT),
        capture_output=True,
        text=True,
        env=_module_env(),
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(output_json.read_text(encoding="utf-8"))
    assert payload["dataset"] == "synthetic_v1"
    assert "structure_only_core" in payload["metrics"]


def test_demo_scripts_run(tmp_path: Path) -> None:
    parse_output = tmp_path / "qe_parse_summary.json"
    parse_proc = subprocess.run(
        [
            sys.executable,
            str(RELEASE_ROOT / "scripts" / "demo_qe_parse.py"),
            "--output",
            str(parse_output),
        ],
        cwd=str(RELEASE_ROOT),
        capture_output=True,
        text=True,
        env=_module_env(),
    )
    assert parse_proc.returncode == 0, parse_proc.stderr
    parse_payload = json.loads(parse_output.read_text(encoding="utf-8"))
    assert parse_payload["demo"] == "qe_parse"
    assert parse_payload["calculation"]["ecutwfc_Ry"] == 50.0

    retrieval_output = tmp_path / "synthetic_benchmark.json"
    retrieval_proc = subprocess.run(
        [
            sys.executable,
            str(RELEASE_ROOT / "scripts" / "demo_retrieval.py"),
            "--output",
            str(retrieval_output),
        ],
        cwd=str(RELEASE_ROOT),
        capture_output=True,
        text=True,
        env=_module_env(),
    )
    assert retrieval_proc.returncode == 0, retrieval_proc.stderr
    retrieval_payload = json.loads(retrieval_output.read_text(encoding="utf-8"))
    assert retrieval_payload["dataset"] == "synthetic_v1"

    autofill_output = tmp_path / "guarded_autofill.json"
    autofill_proc = subprocess.run(
        [
            sys.executable,
            str(RELEASE_ROOT / "scripts" / "demo_guarded_autofill.py"),
            "--output",
            str(autofill_output),
        ],
        cwd=str(RELEASE_ROOT),
        capture_output=True,
        text=True,
        env=_module_env(),
    )
    assert autofill_proc.returncode == 0, autofill_proc.stderr
    autofill_payload = json.loads(autofill_output.read_text(encoding="utf-8"))
    assert autofill_payload["transfer_mode"] == "partial"
    assert "nk1" in autofill_payload["withheld_fields"]


def test_cli_accepts_cases_json(tmp_path: Path) -> None:
    input_json = tmp_path / "public_source.json"
    cases_json = tmp_path / "public_cases.json"
    output_json = tmp_path / "results.json"
    sample_public = [
        {
            "jid": "sample-1",
            "formula": "Si2",
            "spg_symbol": "Fd-3m",
            "structure": {
                "lattice_mat": [
                    [0.0, 5.130606450784521, 5.130606450784521],
                    [5.130606450784521, 0.0, 5.130606450784521],
                    [5.130606450784521, 5.130606450784521, 0.0],
                ],
                "coords": [
                    [0.0, 0.0, 0.0],
                    [2.565303225392261, 2.565303225392261, 2.565303225392261],
                ],
                "elements": ["Si", "Si"],
            },
            "optb88vdw_bandgap": 0.6,
            "formation_energy_peratom": -44.6,
        },
        {
            "jid": "sample-2",
            "formula": "Si2",
            "spg_symbol": "Fd-3m",
            "structure": {
                "lattice_mat": [
                    [0.0, 5.160606450784521, 5.130606450784521],
                    [5.130606450784521, 0.0, 5.130606450784521],
                    [5.130606450784521, 5.130606450784521, 0.0],
                ],
                "coords": [
                    [0.0, 0.0, 0.0],
                    [2.565303225392261, 2.565303225392261, 2.565303225392261],
                ],
                "elements": ["Si", "Si"],
            },
            "optb88vdw_bandgap": 0.58,
            "formation_energy_peratom": -44.58,
        },
        {
            "jid": "sample-3",
            "formula": "Si1",
            "spg_symbol": "Fm-3m",
            "structure": {
                "lattice_mat": [[0.0, 2.05, 2.05], [2.05, 0.0, 2.05], [2.05, 2.05, 0.0]],
                "coords": [[0.0, 0.0, 0.0]],
                "elements": ["Si"],
            },
            "optb88vdw_bandgap": 0.0,
            "formation_energy_peratom": -21.7,
        },
        {
            "jid": "sample-4",
            "formula": "Si1",
            "spg_symbol": "Fm-3m",
            "structure": {
                "lattice_mat": [[0.0, 2.07, 2.05], [2.05, 0.0, 2.05], [2.05, 2.05, 0.0]],
                "coords": [[0.0, 0.0, 0.0]],
                "elements": ["Si"],
            },
            "optb88vdw_bandgap": 0.0,
            "formation_energy_peratom": -21.68,
        },
    ]
    input_json.write_text(json.dumps(sample_public, ensure_ascii=False, indent=2), encoding="utf-8")

    build_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "qe_guarded_reuse.cli.build_public_mini_polymorph_dataset",
            "--input-json",
            str(input_json),
            "--output",
            str(cases_json),
            "--max-groups",
            "4",
            "--per-group",
            "3",
        ],
        cwd=str(RELEASE_ROOT),
        capture_output=True,
        text=True,
        env=_module_env(),
    )
    assert build_proc.returncode == 0, build_proc.stderr

    bench_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "qe_guarded_reuse.cli.qe_knowledge_benchmark",
            "--cases-json",
            str(cases_json),
            "--output",
            str(output_json),
        ],
        cwd=str(RELEASE_ROOT),
        capture_output=True,
        text=True,
        env=_module_env(),
    )
    assert bench_proc.returncode == 0, bench_proc.stderr
    payload = json.loads(output_json.read_text(encoding="utf-8"))
    assert payload["dataset"] == cases_json.name
    assert payload["record_count"] >= 2


def test_committed_validation_inputs_and_tio2_replay(tmp_path: Path) -> None:
    corpus = json.loads(
        (BENCHMARK_DATA_DIR / "public_mini_polymorph_v2_candidate_617f.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(corpus) == 5777

    tio2_matrix = json.loads(
        (ARTIFACTS_DIR / "tio2_autofill_case_matrix.json").read_text(encoding="utf-8")
    )
    tio2_fixtures = json.loads(
        (ARTIFACTS_DIR / "tio2_autofill_fixture_library.json").read_text(encoding="utf-8")
    )
    tio2_manifest = json.loads(
        (ARTIFACTS_DIR / "tio2_autofill_execution_manifest.json").read_text(encoding="utf-8")
    )
    breadth_matrix = json.loads(
        (ARTIFACTS_DIR / "polymorph_family_breadth_case_matrix.json").read_text(encoding="utf-8")
    )
    breadth_fixtures = json.loads(
        (ARTIFACTS_DIR / "polymorph_family_breadth_fixture_library.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(tio2_matrix["cases"]) == 52
    assert len(tio2_manifest["cases"]) == 52
    assert len(tio2_fixtures["candidate_precedents"]) == 23
    assert len(breadth_matrix["cases"]) == 22
    assert len(breadth_fixtures["candidate_precedents"]) == 15

    results_path = tmp_path / "tio2_results.json"
    summary_path = tmp_path / "tio2_summary.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "qe_guarded_reuse.cli.evaluate_tio2_autofill_matrix",
            "--manifest",
            str(ARTIFACTS_DIR / "tio2_autofill_execution_manifest.json"),
            "--results",
            str(results_path),
            "--summary",
            str(summary_path),
        ],
        cwd=str(RELEASE_ROOT),
        capture_output=True,
        text=True,
        env=_module_env(),
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["cases"] == 52
    assert summary["overall"]["eligible_field_transfer_recall"] == 1.0
    assert summary["overall"]["unsafe_field_transfer_rate"] == 0.0
    assert summary["overall"]["abstention_precision"] == 1.0
    assert summary["overall"]["abstention_recall"] == 1.0


@pytest.mark.skipif(
    not all(path.exists() for path in GENERATED_HEADLINE_PATHS),
    reason="generated numerical artifacts are not included in a clean checkout",
)
def test_generated_artifacts_match_expected_headlines_when_present() -> None:
    independent_results = json.loads(
        (BENCHMARK_DIR / "public_mini_polymorph_v2_candidate_617f.independent_results.json").read_text(
            encoding="utf-8"
        )
    )
    assert independent_results["record_count"] == 5777
    assert independent_results["query_count"] == 3352
    assert independent_results["metrics"]["formula_only"]["same_polymorph_accuracy"] == 0.482995
    assert independent_results["metrics"]["structure_only_core"]["top1_accuracy"] == 0.836814
    assert independent_results["metrics"]["structure_only_core"]["same_polymorph_accuracy"] == 0.843974
    assert independent_results["metrics"]["structure_only_core"]["hard_negative_fp_rate"] == 0.156026

    symmetry_probe = json.loads(
        (
            BENCHMARK_DIR / "public_mini_polymorph_v2_candidate_617f.independent_symmetry_probe.json"
        ).read_text(encoding="utf-8")
    )
    assert symmetry_probe["metrics"]["spacegroup_only"]["same_polymorph_accuracy"] == 0.826969
    assert symmetry_probe["metrics"]["symmetry_only"]["same_polymorph_accuracy"] == 0.830251

    structurematcher = json.loads(
        (
            BENCHMARK_DIR / "public_mini_polymorph_v2_candidate_617f.structurematcher_formula_gated.json"
        ).read_text(encoding="utf-8")
    )
    assert structurematcher["metrics"]["same_polymorph_accuracy"] == 0.761337

    soap = json.loads(
        (
            BENCHMARK_DIR
            / "public_mini_polymorph_v2_candidate_617f.soap_cosine_stronger_n6_l6_s03_formula_gated.json"
        ).read_text(encoding="utf-8")
    )
    assert soap["metrics"]["same_polymorph_accuracy"] == 0.783711

    grid_sensitivity = json.loads(
        (
            BENCHMARK_DIR
            / "public_mini_polymorph_v2_candidate_617f.independent_grid_symmetry_volume_sensitivity.json"
        ).read_text(encoding="utf-8")
    )
    assert grid_sensitivity["search"]["selected_group_scales"]["symmetry"] == 0.75
    assert grid_sensitivity["search"]["selected_group_scales"]["volume"] == 0.5
    assert grid_sensitivity["metrics"]["default"]["test"]["top1_accuracy"] == 0.837838
    assert grid_sensitivity["metrics"]["selected"]["test"]["same_polymorph_accuracy"] == 0.852853

    volume_fingerprint = json.loads(
        (
            BENCHMARK_DIR
            / "public_mini_polymorph_v2_candidate_617f.independent_volume_fingerprint_swap_sensitivity.json"
        ).read_text(encoding="utf-8")
    )
    assert (
        volume_fingerprint["metrics"]["swapped_volume_fingerprint"]["test"]["same_polymorph_accuracy"]
        == 0.854354
    )

    comparator_invariance = json.loads(
        (
            BENCHMARK_DIR
            / "public_mini_polymorph_v2_candidate_617f.independent_input_invariance.json"
        ).read_text(encoding="utf-8")
    )
    assert comparator_invariance["case_count"] == 5777
    assert comparator_invariance["structurematcher_and_soap_inputs_identical"] is True
    assert all(
        mismatch_count == 0
        for mismatch_count in comparator_invariance["exact_field_mismatch_counts"].values()
    )

    core_results = json.loads(
        (BENCHMARK_DIR / "public_mini_polymorph_v2_candidate_617f.core_results.json").read_text(
            encoding="utf-8"
        )
    )
    assert core_results["record_count"] == 5777
    assert core_results["query_count"] == 3352
    assert core_results["metrics"]["formula_only"]["same_polymorph_accuracy"] == 0.482995
    assert core_results["metrics"]["structure_only_core"]["same_polymorph_accuracy"] == 0.906325

    autofill_summary = json.loads(
        (ARTIFACTS_DIR / "tio2_autofill_eval_summary.json").read_text(encoding="utf-8")
    )
    assert autofill_summary["cases"] == 52
    assert autofill_summary["overall"]["unsafe_transfer_rate"] == 0.0
    assert autofill_summary["groups"]["cell_representation_partial_transfer"]["correct_transfer_rate"] == 1.0
    assert autofill_summary["groups"]["method_signature_guard"]["correct_transfer_rate"] == 1.0
    assert autofill_summary["groups"]["objective_compatibility_guard"]["correct_transfer_rate"] == 1.0
    assert autofill_summary["groups"]["accuracy_directionality_guard"]["correct_transfer_rate"] == 1.0
    assert autofill_summary["overall"]["eligible_field_transfer_recall"] == 1.0
    assert autofill_summary["overall"]["unnecessary_exclusion_rate"] == 0.0
    assert autofill_summary["overall"]["unsafe_field_transfer_rate"] == 0.0

    breadth_summary = json.loads(
        (ARTIFACTS_DIR / "polymorph_family_breadth_eval_summary.json").read_text(encoding="utf-8")
    )
    assert breadth_summary["cases"] == 22
    assert breadth_summary["overall"]["top1_correct_source_rate"] == 1.0
    assert breadth_summary["overall"]["correct_transfer_rate"] == 1.0
    assert breadth_summary["overall"]["unsafe_transfer_rate"] == 0.0
    assert breadth_summary["overall"]["eligible_field_transfer_recall"] == 1.0
    assert breadth_summary["overall"]["eligible_fields"] == 102
    assert breadth_summary["overall"]["unsafe_field_transfer_rate"] == 0.0
    assert breadth_summary["overall"]["unsafe_field_opportunities"] == 30
    assert breadth_summary["overall"]["abstention_precision"] == 1.0
    assert breadth_summary["overall"]["abstention_recall"] == 1.0
    assert breadth_summary["groups"]["objective_compatibility_guard"]["cases"] == 1

    breadth_manifest = json.loads(
        (ARTIFACTS_DIR / "polymorph_family_breadth_execution_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert breadth_manifest["study_id"] == "polymorph_family_breadth_v2_strict"
    assert all(
        case["query"].get("require_compatibility_metadata") is True
        and case["query"].get("method_signature")
        and case["query"].get("scientific_objective")
        and case["query"].get("accuracy_profile")
        for case in breadth_manifest["cases"]
    )

    real_qe = json.loads(
        (QE_CASE_STUDY_ARTIFACTS_DIR / "headline_summary.json").read_text(encoding="utf-8")
    )
    assert real_qe["software"]["quantum_espresso_version"] == "7.5"
    assert real_qe["actual_qe_calculations"]["total"] == 85
    assert real_qe["actual_qe_calculations"]["tio2_extension_cases"] == 16
    assert real_qe["key_observations"]["nonconverged_trap_detected"] is True
    assert real_qe["key_observations"]["tio2_75Ry_energy_error_meV_per_atom"] > 1.0
    assert real_qe["key_observations"]["tio2_37p5Ry_force_error_eV_per_A"] < 0.01
    assert real_qe["key_observations"]["tio2_naive_to_derived_qe_wall_ratio"] > 2.0
    assert real_qe["guardrail_ablation"]["naive_top1_copy"]["unsafe_case_approval_rate"] == 1.0
    assert real_qe["guardrail_ablation"]["qeguard_strict"]["unsafe_case_approval_rate"] == 0.0
    assert not (ARTIFACTS_DIR / "tio2_api_backed_subset_summary.json").exists()

def test_policy_kernel_masks_representation_sensitive_fields() -> None:
    structure_payload = {
        "formula": "TiO2",
        "descriptors": {
            "reduced_formula": "TiO2",
            "spacegroup_number": 141,
            "atom_count": 6,
            "primitive_atom_count": 6,
            "primitive_volume_per_atom_bohr3": 216.4,
        },
    }
    candidate_record = {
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
    requested_workflow = dict(candidate_record["workflow_context"])
    relation = classify_autofill_candidate_relation(
        structure_payload=structure_payload,
        candidate_record=candidate_record,
        requested_workflow_context=requested_workflow,
    )
    assert relation["representation_relation"] == "primitive_conventional_shift"

    tripled_cell = {
        **structure_payload,
        "descriptors": {
            **structure_payload["descriptors"],
            "atom_count": 18,
        },
    }
    tripled_relation = classify_autofill_candidate_relation(
        structure_payload=tripled_cell,
        candidate_record={
            **candidate_record,
            "structure": {
                **candidate_record["structure"],
                "descriptors": {
                    **candidate_record["structure"]["descriptors"],
                    "atom_count": 6,
                },
            },
        },
        requested_workflow_context=requested_workflow,
    )
    assert tripled_relation["representation_relation"] == "primitive_conventional_shift"

    quality = evaluate_autofill_candidate_quality(candidate_record)
    assert quality["status"] == "pass"

    plan = build_flow_autofill_plan(
        {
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
        },
        build_parameter_bundle(candidate_record),
    )
    reasons = infer_autofill_mask_reasons(
        structure_payload=structure_payload,
        candidate_record=candidate_record,
        requested_workflow_context=requested_workflow,
    )
    masked = apply_autofill_masking(
        {
            "drawflow": {
                "377369": {
                    "data": {
                        "14": {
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
        },
        plan=plan,
        masked_bundle_reasons=reasons,
    )
    assert "nk1" in masked["withheld_fields"]
    assert "smearing" not in masked["withheld_fields"]
    assert masked["transfer_mode"] == "partial"

    ambiguous_structure = {
        **structure_payload,
        "descriptors": {
            **structure_payload["descriptors"],
            "atom_count": 12,
            "spacegroup_number": 1,
            "primitive_volume_per_atom_bohr3": 216.31,
        },
    }
    ambiguous_reasons = infer_autofill_mask_reasons(
        structure_payload=ambiguous_structure,
        candidate_record=candidate_record,
        requested_workflow_context=requested_workflow,
    )
    assert ambiguous_reasons["kgrid"] == "cell_representation_changed"
    assert ambiguous_reasons["smearing"] == "cell_representation_changed"

    missing_workflow_record = dict(candidate_record)
    missing_workflow_record.pop("workflow_context")
    strict_method = {"input_dft": "PBE"}
    strict_accuracy = {
        "tier": "standard",
        "energy_tolerance_meV_per_atom": 1.0,
        "verification_status": "verified",
    }
    missing_workflow_record["method_signature"] = strict_method
    missing_workflow_record["scientific_objective"] = "total_energy"
    missing_workflow_record["accuracy_profile"] = strict_accuracy
    missing_workflow_reasons = infer_autofill_mask_reasons(
        structure_payload=candidate_record["structure"],
        candidate_record=missing_workflow_record,
        requested_workflow_context=requested_workflow,
        requested_method_signature=strict_method,
        requested_scientific_objective="total_energy",
        requested_accuracy_profile=strict_accuracy,
        require_compatibility_metadata=True,
    )
    assert missing_workflow_reasons["kgrid"] == "workflow_context_sensitive"
    assert missing_workflow_reasons["smearing"] == "workflow_context_sensitive"


def test_policy_kernel_requires_method_and_objective_compatibility() -> None:
    pseudo_sha = "a" * 64
    candidate = {
        "method_signature": {
            "input_dft": "PBE",
            "spin_mode": "nonmagnetic",
            "spin_orbit": False,
            "assume_isolated": "2D",
            "pseudopotentials": {
                "Mo": {"filename": "Mo.upf", "sha256": pseudo_sha},
                "S": {"filename": "S.upf", "sha256": "b" * 64},
            },
        },
        "scientific_objective": "total_energy",
        "calculation": {
            "xc_functional": "PBE",
            "ecutwfc_Ry": 35.0,
            "ecutrho_Ry": 280.0,
            "occupation_strategy": "fixed",
            "kgrid": [12, 12, 1],
        },
        "result": {"converged": True},
        "quality": {"reliability": "high"},
    }
    requested_method = dict(candidate["method_signature"])
    compatible = evaluate_method_compatibility(candidate, requested_method)
    assert compatible["status"] == "compatible"
    assert evaluate_objective_compatibility(candidate, "energy")["status"] == "compatible"
    candidate["accuracy_profile"] = {
        "tier": "standard",
        "energy_tolerance_meV_per_atom": 2.0,
    }
    assert evaluate_accuracy_compatibility(candidate, "screening")["status"] == "compatible"
    assert evaluate_accuracy_compatibility(candidate, "high_accuracy")["status"] == "incompatible"

    incompatible_method = dict(requested_method)
    incompatible_method["pseudopotentials"] = {
        **requested_method["pseudopotentials"],
        "Mo": {"filename": "Mo.upf", "sha256": "c" * 64},
    }
    quality = evaluate_autofill_candidate_quality(
        candidate,
        requested_method_signature=incompatible_method,
        requested_scientific_objective="forces",
        requested_accuracy_profile="high_accuracy",
        require_compatibility_metadata=True,
    )
    assert quality["status"] == "fail"
    assert "pseudopotential_mismatch:Mo" in quality["reasons"]
    assert "scientific_objective_mismatch" in quality["reasons"]
    assert "accuracy_tier_insufficient" in quality["reasons"]

    reasons = infer_autofill_mask_reasons(
        structure_payload={},
        candidate_record=candidate,
        requested_workflow_context={},
        requested_method_signature=requested_method,
        requested_scientific_objective="phonons",
        requested_accuracy_profile="high_accuracy",
        require_compatibility_metadata=True,
    )
    assert reasons["xc_functional"] == "target_method_declared"
    assert reasons["ecutwfc_Ry"] == "accuracy_profile_incompatible"
    assert reasons["kgrid"] == "accuracy_profile_incompatible"
    assert reasons["occupation_strategy"] == "accuracy_profile_incompatible"


def test_policy_kernel_uses_numeric_objective_specific_accuracy_evidence() -> None:
    candidate = {
        "scientific_objective": "total_energy",
        "accuracy_profile": {
            "tier": "high_accuracy",
            "energy_tolerance_meV_per_atom": 2.0,
            "verification_status": "verified",
        },
    }
    loose_enough = evaluate_accuracy_compatibility(
        candidate,
        {
            "tier": "standard",
            "energy_tolerance_meV_per_atom": 2.0,
            "verification_status": "verified",
        },
        requested_scientific_objective="total_energy",
        require_quantitative_evidence=True,
    )
    assert loose_enough["status"] == "compatible"

    too_loose = evaluate_accuracy_compatibility(
        candidate,
        {
            "tier": "high_accuracy",
            "energy_tolerance_meV_per_atom": 1.0,
            "verification_status": "verified",
        },
        requested_scientific_objective="total_energy",
        require_quantitative_evidence=True,
    )
    assert too_loose["status"] == "incompatible"
    assert (
        "accuracy_tolerance_insufficient:energy_tolerance_meV_per_atom"
        in too_loose["reasons"]
    )

    wrong_evidence_kind = evaluate_accuracy_compatibility(
        candidate,
        {
            "tier": "high_accuracy",
            "verification_status": "verified",
        },
        requested_scientific_objective="forces",
        require_quantitative_evidence=True,
    )
    assert wrong_evidence_kind["status"] == "insufficient_metadata"
    assert (
        "missing_requested_accuracy_evidence:force_tolerance_eV_per_A"
        in wrong_evidence_kind["reasons"]
    )


def test_policy_kernel_defaults_unvalidated_objectives_to_incompatible() -> None:
    candidate = {"scientific_objective": "dos"}
    result = evaluate_objective_compatibility(candidate, "dos")
    assert result["status"] == "incompatible"
    assert result["reasons"] == ["unsupported_scientific_objective:dos"]
    assert evaluate_objective_compatibility(candidate, "scf")["status"] == "incompatible"
    assert evaluate_objective_compatibility(candidate, "relax")["status"] == "incompatible"


def test_policy_kernel_rejects_nonfinite_or_negative_accuracy_evidence() -> None:
    candidate = {
        "accuracy_profile": {
            "tier": "high_accuracy",
            "energy_tolerance_meV_per_atom": float("nan"),
            "verification_status": "verified",
        }
    }
    result = evaluate_accuracy_compatibility(
        candidate,
        {
            "tier": "high_accuracy",
            "energy_tolerance_meV_per_atom": 1.0,
            "verification_status": "verified",
        },
        requested_scientific_objective="total_energy",
        require_quantitative_evidence=True,
    )
    assert result["status"] == "insufficient_metadata"
    assert "missing_accuracy_evidence:energy_tolerance_meV_per_atom" in result["reasons"]

    negative_request = evaluate_accuracy_compatibility(
        candidate,
        {
            "tier": "high_accuracy",
            "energy_tolerance_meV_per_atom": -1.0,
            "verification_status": "verified",
        },
        requested_scientific_objective="total_energy",
        require_quantitative_evidence=True,
    )
    assert negative_request["status"] == "insufficient_metadata"
    assert (
        "missing_requested_accuracy_evidence:energy_tolerance_meV_per_atom"
        in negative_request["reasons"]
    )


def test_policy_kernel_reports_global_heuristics_as_diagnostics_not_accuracy_proof() -> None:
    candidate = {
        "calculation": {"ecutwfc_Ry": 40.0, "ecutrho_Ry": 80.0},
        "result": {"converged": True},
        "warning_count": 20,
    }
    quality = evaluate_autofill_candidate_quality(candidate)
    assert quality["status"] == "pass"
    assert quality["diagnostics"] == []
    assert quality["diagnostic_values"]["ecutrho_to_ecutwfc"] == 2.0
    assert quality["diagnostic_values"]["untyped_warning_count"] == 20


def test_reciprocal_spacing_kgrid_derivation_handles_3d_and_2d_supercells() -> None:
    si_a = 5.431
    si = derive_kgrid_from_reciprocal_spacing(
        source_cell=((si_a, 0.0, 0.0), (0.0, si_a, 0.0), (0.0, 0.0, si_a)),
        source_kgrid=(7, 7, 7),
        target_cell=(
            (0.0, si_a / 2.0, si_a / 2.0),
            (si_a / 2.0, 0.0, si_a / 2.0),
            (si_a / 2.0, si_a / 2.0, 0.0),
        ),
    )
    assert si["kgrid"] == [12, 12, 12]

    mos2 = derive_kgrid_from_reciprocal_spacing(
        source_cell=((3.18, 0.0, 0.0), (-1.59, 2.75396, 0.0), (0.0, 0.0, 20.0)),
        source_kgrid=(6, 6, 1),
        target_cell=((6.36, 0.0, 0.0), (-3.18, 5.50792, 0.0), (0.0, 0.0, 20.0)),
        periodic_axes=(0, 1),
    )
    assert mos2["kgrid"] == [3, 3, 1]
    assert mos2["status"] == "derived_initial_value_requires_convergence_check"

    with pytest.raises(ValueError, match="positive integers"):
        derive_kgrid_from_reciprocal_spacing(
            source_cell=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            source_kgrid=(4, 0, 4),
            target_cell=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        )


def test_release_tree_has_no_local_absolute_paths() -> None:
    forbidden_fragments = [
        "/" + "Users/ADMIN",
        "C:" + "\\Users\\ADMIN",
    ]
    for path in RELEASE_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".md", ".py", ".json", ".yaml", ".yml", ".toml"}:
            continue
        text = path.read_text(encoding="utf-8")
        for fragment in forbidden_fragments:
            assert fragment not in text, f"{fragment} found in {path}"

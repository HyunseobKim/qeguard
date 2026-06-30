from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from qe_guarded_reuse.paths import BENCHMARK_DATA_DIR, RELEASE_ROOT
from qe_guarded_reuse.policy.autofill import (
    apply_autofill_masking,
    build_flow_autofill_plan,
    build_parameter_bundle,
    classify_autofill_candidate_relation,
    evaluate_autofill_candidate_quality,
    infer_autofill_mask_reasons,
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
    assert "smearing" in masked["withheld_fields"]
    assert masked["transfer_mode"] == "partial"


def test_release_tree_has_no_local_absolute_paths() -> None:
    forbidden_fragments = {
        str(Path.home()),
        str(Path.home()).replace("\\", "/"),
    }
    forbidden_fragments.discard("")
    for path in RELEASE_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".md", ".py", ".json", ".yaml", ".yml", ".toml"}:
            continue
        text = path.read_text(encoding="utf-8")
        for fragment in forbidden_fragments:
            assert fragment not in text, f"{fragment} found in {path}"
